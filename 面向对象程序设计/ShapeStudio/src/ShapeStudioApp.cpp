#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <windowsx.h>
#include <commdlg.h>
#include <objbase.h>
#include <gdiplus.h>

#include "ShapeDocument.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifdef _MSC_VER
#pragma comment(linker, "\"/manifestdependency:type='win32' " \
    "name='Microsoft.Windows.Common-Controls' version='6.0.0.0' " \
    "processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")
#endif

namespace gp = Gdiplus;
namespace sh = shapes;

namespace {

// 布局常量
constexpr int kDefaultW = 1280;
constexpr int kDefaultH = 820;
constexpr int kLeftW = 215;
constexpr int kRightW = 265;
constexpr int kStatusH = 28;
constexpr int kCanvasPad = 12;

// 菜单与控件 ID
enum ControlId {
    IDM_FILE_NEW = 1001, IDM_FILE_OPEN, IDM_FILE_SAVE, IDM_FILE_SAVEAS, IDM_FILE_EXIT,
    IDM_DRAW_SELECT = 1010, IDM_DRAW_SEG, IDM_DRAW_POLYLINE, IDM_DRAW_TRI,
    IDM_DRAW_RECT, IDM_DRAW_POLYGON, IDM_DRAW_CIRCLE, IDM_DRAW_ELLIPSE, IDM_DRAW_DIALOG,
    IDM_EDIT_UNDO = 1030, IDM_EDIT_ROTCW, IDM_EDIT_ROTCCW, IDM_EDIT_DUP, IDM_EDIT_DEL,
    IDM_VIEW_LABELS = 1040, IDM_VIEW_DEMO,

    IDC_TOOL_BASE = 2000,   // 2000..2007 对应 8 个工具按钮
    IDC_BTN_DIALOG = 2010,
    IDC_LIST_SHAPES = 2011,
    IDC_STATIC_COUNTS = 2012,

    IDC_PROP_INFO = 2100,
    IDC_EDIT_NAME = 2101,
    IDC_EDIT_X = 2102,
    IDC_EDIT_Y = 2103,
    IDC_BTN_APPLY_POS = 2104,
    IDC_BTN_COLOR = 2105,
    IDC_COLOR_PREVIEW = 2106,
    IDC_COMBO_WIDTH = 2107,
    IDC_COMBO_STYLE = 2108,
    IDC_BTN_ROTCCW = 2109,
    IDC_BTN_ROTCW = 2110,
    IDC_BTN_DUP = 2111,
    IDC_BTN_DEL = 2112,
    IDC_LBL_COUNTS = 2200,

    // 参数新建对话框控件 ID
    IDC_DLG_TYPE = 3001,
    IDC_DLG_NAME = 3002,
    IDC_DLG_LBL1 = 3010, IDC_DLG_VAL1 = 3011,
    IDC_DLG_LBL2 = 3012, IDC_DLG_VAL2 = 3013,
    IDC_DLG_LBL3 = 3014, IDC_DLG_VAL3 = 3015,
    IDC_DLG_LBL4 = 3016, IDC_DLG_VAL4 = 3017,
    IDC_DLG_HINT = 3018,
    IDC_DLG_OK = 3020,
    IDC_DLG_CANCEL = 3021,
};

enum class Tool { Select = 0, Segment, Polyline, Triangle, Rectangle, Polygon, Circle, Ellipse };

constexpr double kWidthOptions[] = {1.0, 2.0, 3.0, 4.0, 6.0, 8.0};

std::wstring Fmt(double v, int prec = 2) {
    std::wostringstream ss;
    ss << std::fixed << std::setprecision(prec) << v;
    return ss.str();
}

std::wstring GetWindowTextStr(HWND h) {
    int len = GetWindowTextLengthW(h);
    std::wstring s(len + 1, L'\0');
    GetWindowTextW(h, &s[0], len + 1);
    s.resize(len);
    return s;
}

gp::Color ToGdip(const sh::RgbColor& c, BYTE alpha = 255) {
    return gp::Color(alpha, c.r, c.g, c.b);
}

gp::Color SoftFill(const sh::RgbColor& c) {
    auto mix = [](int ch) -> BYTE { return static_cast<BYTE>(ch * 0.16 + 255 * 0.84); };
    return gp::Color(225, mix(c.r), mix(c.g), mix(c.b));
}

void SetupPen(gp::Pen& pen, sh::LineStyle style) {
    pen.SetLineJoin(gp::LineJoinRound);
    pen.SetStartCap(gp::LineCapRound);
    pen.SetEndCap(gp::LineCapRound);
    switch (style) {
        case sh::LineStyle::Dash:    pen.SetDashStyle(gp::DashStyleDash); break;
        case sh::LineStyle::Dot:     pen.SetDashStyle(gp::DashStyleDot); break;
        case sh::LineStyle::DashDot: pen.SetDashStyle(gp::DashStyleDashDot); break;
        default:                     pen.SetDashStyle(gp::DashStyleSolid); break;
    }
}

bool ParseDouble(const std::wstring& text, double& out) {
    try {
        size_t pos = 0;
        out = std::stod(text, &pos);
        return std::isfinite(out) && pos > 0;
    } catch (...) {
        return false;
    }
}

// 解析 "x1,y1; x2,y2; ..." 格式的顶点列表
bool ParsePointList(const std::wstring& text, std::vector<sh::PointD>& out) {
    out.clear();
    std::wstring cleaned = text;
    for (wchar_t& c : cleaned) {
        if (c == L'；' || c == L'\n') c = L';';
        if (c == L'，') c = L',';
    }
    std::wistringstream ss(cleaned);
    std::wstring token;
    while (std::getline(ss, token, L';')) {
        size_t comma = token.find(L',');
        if (comma == std::wstring::npos) {
            if (token.find_first_not_of(L" \t\r") == std::wstring::npos) continue;
            return false;
        }
        double x = 0, y = 0;
        if (!ParseDouble(token.substr(0, comma), x) || !ParseDouble(token.substr(comma + 1), y)) {
            return false;
        }
        out.push_back({x, y});
    }
    return !out.empty();
}

// ---------------- 模态“按参数新建图形”对话框 ----------------
struct NewShapeDialog {
    HINSTANCE hInst = nullptr;
    HFONT hFont = nullptr;
    HWND hwnd = nullptr;
    sh::RgbColor color = sh::kDefaultColor;
    double lineWidth = 2.5;
    sh::LineStyle lineStyle = sh::LineStyle::Solid;
    std::unique_ptr<sh::Shape> result;
    bool done = false;

    void UpdateFieldsForType(int idx) {
        HWND lbls[4] = {GetDlgItem(hwnd, IDC_DLG_LBL1), GetDlgItem(hwnd, IDC_DLG_LBL2),
                        GetDlgItem(hwnd, IDC_DLG_LBL3), GetDlgItem(hwnd, IDC_DLG_LBL4)};
        HWND vals[4] = {GetDlgItem(hwnd, IDC_DLG_VAL1), GetDlgItem(hwnd, IDC_DLG_VAL2),
                        GetDlgItem(hwnd, IDC_DLG_VAL3), GetDlgItem(hwnd, IDC_DLG_VAL4)};
        HWND hint = GetDlgItem(hwnd, IDC_DLG_HINT);

        auto show = [&](int i, bool vis, const wchar_t* label = L"", const wchar_t* defVal = L"") {
            ShowWindow(lbls[i], vis ? SW_SHOW : SW_HIDE);
            ShowWindow(vals[i], vis ? SW_SHOW : SW_HIDE);
            if (vis) { SetWindowTextW(lbls[i], label); SetWindowTextW(vals[i], defVal); }
        };

        switch (static_cast<sh::ShapeType>(idx)) {
            case sh::ShapeType::Segment:
                show(0, true, L"起点 X1：", L"120"); show(1, true, L"起点 Y1：", L"120");
                show(2, true, L"终点 X2：", L"360"); show(3, true, L"终点 Y2：", L"240");
                SetWindowTextW(hint, L"提示：输入线段两端点在画布中的像素坐标。");
                break;
            case sh::ShapeType::Rectangle:
                show(0, true, L"中心 X：", L"360"); show(1, true, L"中心 Y：", L"260");
                show(2, true, L"宽度 W：", L"180"); show(3, true, L"高度 H：", L"110");
                SetWindowTextW(hint, L"提示：输入矩形中心坐标及宽高（像素）。");
                break;
            case sh::ShapeType::Circle:
                show(0, true, L"圆心 X：", L"360"); show(1, true, L"圆心 Y：", L"260");
                show(2, true, L"半径 R：", L"85");  show(3, false);
                SetWindowTextW(hint, L"提示：输入圆心坐标与正半径。");
                break;
            case sh::ShapeType::Ellipse:
                show(0, true, L"中心 X：", L"360"); show(1, true, L"中心 Y：", L"260");
                show(2, true, L"水平半轴 a：", L"120"); show(3, true, L"竖直半轴 b：", L"65");
                SetWindowTextW(hint, L"提示：输入椭圆中心与两个半轴长度。");
                break;
            case sh::ShapeType::Triangle:
                show(0, true, L"顶点列表：", L"240,120; 140,300; 340,300");
                show(1, false); show(2, false); show(3, false);
                SetWindowTextW(hint, L"格式：x1,y1; x2,y2; x3,y3（3 个不共线顶点）。");
                break;
            case sh::ShapeType::Polyline:
                show(0, true, L"顶点列表：", L"100,260; 180,170; 260,260; 340,170");
                show(1, false); show(2, false); show(3, false);
                SetWindowTextW(hint, L"格式：x1,y1; x2,y2; ...（至少 2 个顶点）。");
                break;
            case sh::ShapeType::Polygon:
                show(0, true, L"顶点列表：", L"300,140; 390,200; 360,300; 240,300; 210,200");
                show(1, false); show(2, false); show(3, false);
                SetWindowTextW(hint, L"格式：x1,y1; x2,y2; ...（按顺/逆时针输入 ≥3 个顶点）。");
                break;
        }
    }

    bool TryCreate() {
        int idx = static_cast<int>(SendDlgItemMessageW(hwnd, IDC_DLG_TYPE, CB_GETCURSEL, 0, 0));
        std::wstring name = GetWindowTextStr(GetDlgItem(hwnd, IDC_DLG_NAME));
        auto type = static_cast<sh::ShapeType>(idx);
        try {
            double v1 = 0, v2 = 0, v3 = 0, v4 = 0;
            if (type == sh::ShapeType::Segment || type == sh::ShapeType::Rectangle ||
                type == sh::ShapeType::Circle || type == sh::ShapeType::Ellipse) {
                if (!ParseDouble(GetWindowTextStr(GetDlgItem(hwnd, IDC_DLG_VAL1)), v1) ||
                    !ParseDouble(GetWindowTextStr(GetDlgItem(hwnd, IDC_DLG_VAL2)), v2) ||
                    !ParseDouble(GetWindowTextStr(GetDlgItem(hwnd, IDC_DLG_VAL3)), v3)) {
                    throw std::invalid_argument("请输入有效的数值参数");
                }
                if (type != sh::ShapeType::Circle &&
                    !ParseDouble(GetWindowTextStr(GetDlgItem(hwnd, IDC_DLG_VAL4)), v4)) {
                    throw std::invalid_argument("请输入有效的数值参数");
                }
            }
            switch (type) {
                case sh::ShapeType::Segment:
                    result = std::make_unique<sh::Segment>(sh::PointD{v1, v2}, sh::PointD{v3, v4}, name, color, lineWidth, lineStyle);
                    break;
                case sh::ShapeType::Rectangle:
                    result = std::make_unique<sh::Rectangle>(sh::PointD{v1, v2}, v3, v4, name, color, lineWidth, lineStyle);
                    break;
                case sh::ShapeType::Circle:
                    result = std::make_unique<sh::Circle>(sh::PointD{v1, v2}, v3, name, color, lineWidth, lineStyle);
                    break;
                case sh::ShapeType::Ellipse:
                    result = std::make_unique<sh::Ellipse>(sh::PointD{v1, v2}, v3, v4, name, color, lineWidth, lineStyle);
                    break;
                default: {
                    std::vector<sh::PointD> pts;
                    if (!ParsePointList(GetWindowTextStr(GetDlgItem(hwnd, IDC_DLG_VAL1)), pts)) {
                        throw std::invalid_argument("顶点格式错误，请使用 x,y; x,y 形式");
                    }
                    if (type == sh::ShapeType::Triangle) {
                        if (pts.size() != 3) throw std::invalid_argument("三角形必须输入 3 个顶点");
                        result = std::make_unique<sh::Triangle>(std::array<sh::PointD, 3>{pts[0], pts[1], pts[2]}, name, color, lineWidth, lineStyle);
                    } else if (type == sh::ShapeType::Polyline) {
                        result = std::make_unique<sh::Polyline>(pts, name, color, lineWidth, lineStyle);
                    } else {
                        result = std::make_unique<sh::Polygon>(pts, name, color, lineWidth, lineStyle);
                    }
                    break;
                }
            }
            return true;
        } catch (const std::exception& ex) {
            std::string msg = ex.what();
            int len = MultiByteToWideChar(CP_UTF8, 0, msg.c_str(), -1, nullptr, 0);
            std::wstring wmsg(len, L'\0');
            MultiByteToWideChar(CP_UTF8, 0, msg.c_str(), -1, &wmsg[0], len);
            MessageBoxW(hwnd, wmsg.c_str(), L"参数有误", MB_OK | MB_ICONWARNING);
            return false;
        }
    }

    static LRESULT CALLBACK Proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
        NewShapeDialog* self = reinterpret_cast<NewShapeDialog*>(GetWindowLongPtrW(h, GWLP_USERDATA));
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            self = static_cast<NewShapeDialog*>(cs->lpCreateParams);
            SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
            self->hwnd = h;
            return TRUE;
        }
        if (!self) return DefWindowProcW(h, msg, wp, lp);
        switch (msg) {
            case WM_COMMAND: {
                int id = LOWORD(wp), code = HIWORD(wp);
                if (id == IDC_DLG_TYPE && code == CBN_SELCHANGE) {
                    int idx = static_cast<int>(SendDlgItemMessageW(h, IDC_DLG_TYPE, CB_GETCURSEL, 0, 0));
                    self->UpdateFieldsForType(idx);
                } else if (id == IDC_DLG_OK) {
                    if (self->TryCreate()) { self->done = true; DestroyWindow(h); }
                } else if (id == IDC_DLG_CANCEL) {
                    self->done = true; DestroyWindow(h);
                }
                return 0;
            }
            case WM_CLOSE:
                self->done = true;
                DestroyWindow(h);
                return 0;
        }
        return DefWindowProcW(h, msg, wp, lp);
    }

    std::unique_ptr<sh::Shape> Show(HWND parent, int defaultType) {
        static bool registered = false;
        if (!registered) {
            WNDCLASSEXW wc{};
            wc.cbSize = sizeof(wc);
            wc.lpfnWndProc = &NewShapeDialog::Proc;
            wc.hInstance = hInst;
            wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
            wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_BTNFACE + 1);
            wc.lpszClassName = L"ShapeParamDialogClass";
            RegisterClassExW(&wc);
            registered = true;
        }
        DWORD dlgStyle = WS_POPUP | WS_CAPTION | WS_SYSMENU;
        DWORD dlgExStyle = WS_EX_DLGMODALFRAME;
        RECT wr{0, 0, 428, 316};
        AdjustWindowRectEx(&wr, dlgStyle, FALSE, dlgExStyle);
        int dw = wr.right - wr.left;
        int dh = wr.bottom - wr.top;
        RECT pr{};
        GetWindowRect(parent, &pr);
        int dx = pr.left + (pr.right - pr.left - dw) / 2;
        int dy = pr.top + (pr.bottom - pr.top - dh) / 2;

        hwnd = CreateWindowExW(dlgExStyle, L"ShapeParamDialogClass", L"按参数新建图形",
                               dlgStyle, dx, dy, dw, dh,
                               parent, nullptr, hInst, this);
        auto make = [&](const wchar_t* cls, const wchar_t* text, DWORD style, int x, int y, int w, int h, int id) {
            HWND c = CreateWindowExW(0, cls, text, WS_CHILD | WS_VISIBLE | style,
                                     x, y, w, h, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), hInst, nullptr);
            SendMessageW(c, WM_SETFONT, reinterpret_cast<WPARAM>(hFont), TRUE);
            return c;
        };

        make(L"STATIC", L"图形类型：", 0, 22, 22, 84, 22, 0);
        HWND cb = make(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 110, 18, 295, 220, IDC_DLG_TYPE);
        for (int i = 0; i < 7; ++i) {
            SendMessageW(cb, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(sh::ShapeTypeName(static_cast<sh::ShapeType>(i))));
        }
        SendMessageW(cb, CB_SETCURSEL, std::max(0, std::min(6, defaultType)), 0);

        make(L"STATIC", L"图形名称：", 0, 22, 56, 84, 22, 0);
        make(L"EDIT", L"", WS_BORDER | ES_AUTOHSCROLL | WS_TABSTOP, 110, 52, 295, 24, IDC_DLG_NAME);

        for (int i = 0; i < 4; ++i) {
            int ry = 94 + i * 34;
            make(L"STATIC", L"", 0, 22, ry + 3, 86, 22, IDC_DLG_LBL1 + i * 2);
            make(L"EDIT", L"", WS_BORDER | ES_AUTOHSCROLL | WS_TABSTOP, 110, ry, 295, 24, IDC_DLG_VAL1 + i * 2);
        }
        make(L"STATIC", L"", 0, 22, 232, 385, 22, IDC_DLG_HINT);
        make(L"BUTTON", L"确定创建", BS_DEFPUSHBUTTON | WS_TABSTOP, 215, 266, 92, 30, IDC_DLG_OK);
        make(L"BUTTON", L"取消", WS_TABSTOP, 315, 266, 90, 30, IDC_DLG_CANCEL);

        UpdateFieldsForType(std::max(0, std::min(6, defaultType)));
        EnableWindow(parent, FALSE);
        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);

        MSG msg{};
        while (!done && GetMessageW(&msg, nullptr, 0, 0) > 0) {
            if (!IsDialogMessageW(hwnd, &msg)) {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        EnableWindow(parent, TRUE);
        SetForegroundWindow(parent);
        return std::move(result);
    }
};

}  // namespace

// ============================================================================
// 主窗口应用类：原生 Win32 菜单与控件 + GDI+ 双缓冲矢量画布
// ============================================================================
class ShapeStudioApp {
public:
    bool Create(HINSTANCE hInst) {
        hInst_ = hInst;
        hFont_ = CreateFontW(-14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                             DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                             CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Microsoft YaHei UI");
        hBoldFont_ = CreateFontW(-14, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                                 DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                 CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Microsoft YaHei UI");
        hPanelBrush_ = CreateSolidBrush(RGB(245, 247, 250));

        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_HREDRAW | CS_VREDRAW | CS_DBLCLKS;
        wc.lpfnWndProc = &ShapeStudioApp::WndProc;
        wc.hInstance = hInst;
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
        wc.hbrBackground = hPanelBrush_;
        wc.lpszClassName = L"ShapeStudioMainWnd";
        if (!RegisterClassExW(&wc)) return false;

        hMenu_ = BuildMenuBar();
        hwnd_ = CreateWindowExW(0, wc.lpszClassName, L"二维图形绘制和信息显示系统",
                                WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
                                CW_USEDEFAULT, CW_USEDEFAULT, kDefaultW, kDefaultH,
                                nullptr, hMenu_, hInst, this);
        if (!hwnd_) return false;

        CreateControls();
        LoadDemoShapes();
        ShowWindow(hwnd_, SW_SHOW);
        UpdateWindow(hwnd_);
        return true;
    }

    int Run() {
        MSG msg{};
        while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
            if (msg.message == WM_KEYDOWN &&
                (msg.hwnd == hwnd_ || IsChild(hwnd_, msg.hwnd)) &&
                HandleShortcutMessage(msg.wParam)) {
                continue;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        return static_cast<int>(msg.wParam);
    }

    ~ShapeStudioApp() {
        if (hFont_) DeleteObject(hFont_);
        if (hBoldFont_) DeleteObject(hBoldFont_);
        if (hPanelBrush_) DeleteObject(hPanelBrush_);
        if (hColorBrush_) DeleteObject(hColorBrush_);
    }

private:
    HINSTANCE hInst_ = nullptr;
    HWND hwnd_ = nullptr;
    HMENU hMenu_ = nullptr;
    HFONT hFont_ = nullptr;
    HFONT hBoldFont_ = nullptr;
    HBRUSH hPanelBrush_ = nullptr;
    HBRUSH hColorBrush_ = nullptr;

    sh::ShapeDocument doc_;
    int selectedId_ = 0;
    Tool tool_ = Tool::Select;
    bool showLabels_ = true;
    bool dirty_ = false;
    std::wstring currentPath_;
    std::wstring statusHint_ = L"就绪：可点击左侧工具或使用“绘制”菜单/对话框创建图形";

    sh::RgbColor curColor_{27, 54, 93};
    double curWidth_ = 2.5;
    sh::LineStyle curStyle_ = sh::LineStyle::Solid;

    // 鼠标绘图与拖拽状态
    std::vector<sh::PointD> draft_;
    bool dragCreating_ = false;
    bool dragMoving_ = false;
    bool dragChanged_ = false;
    sh::PointD dragStart_{};
    sh::PointD dragCur_{};
    sh::PointD lastMouse_{};
    sh::PointD hoverCanvas_{};
    bool mouseInCanvas_ = false;
    std::string undoBeforeDrag_;
    bool syncingUi_ = false;

    HMENU BuildMenuBar() {
        HMENU bar = CreateMenu();
        HMENU mFile = CreatePopupMenu();
        AppendMenuW(mFile, MF_STRING, IDM_FILE_NEW,    L"新建(&N)\tCtrl+N");
        AppendMenuW(mFile, MF_STRING, IDM_FILE_OPEN,   L"打开(&O)...\tCtrl+O");
        AppendMenuW(mFile, MF_STRING, IDM_FILE_SAVE,   L"保存(&S)\tCtrl+S");
        AppendMenuW(mFile, MF_STRING, IDM_FILE_SAVEAS, L"另存为(&A)...");
        AppendMenuW(mFile, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(mFile, MF_STRING, IDM_FILE_EXIT,   L"退出(&X)");
        AppendMenuW(bar, MF_POPUP, reinterpret_cast<UINT_PTR>(mFile), L"文件(&F)");

        HMENU mDraw = CreatePopupMenu();
        AppendMenuW(mDraw, MF_STRING, IDM_DRAW_SELECT,   L"选择 / 移动 (V)");
        AppendMenuW(mDraw, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(mDraw, MF_STRING, IDM_DRAW_SEG,      L"线段 (S)");
        AppendMenuW(mDraw, MF_STRING, IDM_DRAW_POLYLINE, L"折线 (P)");
        AppendMenuW(mDraw, MF_STRING, IDM_DRAW_TRI,      L"三角形 (T)");
        AppendMenuW(mDraw, MF_STRING, IDM_DRAW_RECT,     L"矩形 (R)");
        AppendMenuW(mDraw, MF_STRING, IDM_DRAW_POLYGON,  L"多边形 (G)");
        AppendMenuW(mDraw, MF_STRING, IDM_DRAW_CIRCLE,   L"圆 (C)");
        AppendMenuW(mDraw, MF_STRING, IDM_DRAW_ELLIPSE,  L"椭圆 (E)");
        AppendMenuW(mDraw, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(mDraw, MF_STRING, IDM_DRAW_DIALOG,   L"按参数新建图形...");
        AppendMenuW(bar, MF_POPUP, reinterpret_cast<UINT_PTR>(mDraw), L"绘制(&D)");

        HMENU mEdit = CreatePopupMenu();
        AppendMenuW(mEdit, MF_STRING, IDM_EDIT_UNDO,   L"撤销(&U)\tCtrl+Z");
        AppendMenuW(mEdit, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(mEdit, MF_STRING, IDM_EDIT_ROTCW,  L"顺时针旋转 15°\tCtrl+R");
        AppendMenuW(mEdit, MF_STRING, IDM_EDIT_ROTCCW, L"逆时针旋转 15°\tCtrl+L");
        AppendMenuW(mEdit, MF_STRING, IDM_EDIT_DUP,    L"复制所选\tCtrl+D");
        AppendMenuW(mEdit, MF_STRING, IDM_EDIT_DEL,    L"删除所选\tDelete");
        AppendMenuW(bar, MF_POPUP, reinterpret_cast<UINT_PTR>(mEdit), L"编辑(&E)");

        HMENU mView = CreatePopupMenu();
        AppendMenuW(mView, MF_STRING | MF_CHECKED, IDM_VIEW_LABELS, L"在画布中显示属性标注");
        AppendMenuW(mView, MF_STRING, IDM_VIEW_DEMO, L"恢复默认示例图形");
        AppendMenuW(bar, MF_POPUP, reinterpret_cast<UINT_PTR>(mView), L"视图(&V)");
        return bar;
    }

    HWND MakeCtrl(const wchar_t* cls, const wchar_t* text, DWORD style, int x, int y, int w, int h, int id, bool bold = false) {
        HWND c = CreateWindowExW(0, cls, text, WS_CHILD | WS_VISIBLE | style,
                                 x, y, w, h, hwnd_, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), hInst_, nullptr);
        SendMessageW(c, WM_SETFONT, reinterpret_cast<WPARAM>(bold ? hBoldFont_ : hFont_), TRUE);
        return c;
    }

    void CreateControls() {
        // ---- 左侧栏：绘图工具 + 对象列表 + 实时静态计数 ----
        MakeCtrl(L"STATIC", L"绘图工具", 0, 12, 10, 190, 20, 0, true);
        const wchar_t* toolLabels[8] = {L"选择/移动", L"线段", L"折线", L"三角形", L"矩形", L"多边形", L"圆", L"椭圆"};
        for (int i = 0; i < 8; ++i) {
            int col = i % 2, row = i / 2;
            DWORD st = BS_AUTORADIOBUTTON | BS_PUSHLIKE | (i == 0 ? WS_GROUP : 0);
            MakeCtrl(L"BUTTON", toolLabels[i], st, 12 + col * 97, 34 + row * 32, 93, 28, IDC_TOOL_BASE + i);
        }
        SendDlgItemMessageW(hwnd_, IDC_TOOL_BASE, BM_SETCHECK, BST_CHECKED, 0);
        MakeCtrl(L"BUTTON", L"按参数新建图形...", 0, 12, 166, 190, 30, IDC_BTN_DIALOG);

        MakeCtrl(L"STATIC", L"图形列表（支持滚动）", 0, 12, 208, 190, 20, 0, true);
        MakeCtrl(L"LISTBOX", L"", WS_BORDER | WS_VSCROLL | LBS_NOTIFY | LBS_NOINTEGRALHEIGHT,
                 0, 0, 0, 0, IDC_LIST_SHAPES);

        MakeCtrl(L"STATIC", L"静态实例计数 (s_count)", 0, 0, 0, 0, 0, IDC_LBL_COUNTS, true);
        HWND hCounts = MakeCtrl(L"EDIT", L"", WS_BORDER | ES_MULTILINE | ES_READONLY, 0, 0, 0, 0, IDC_STATIC_COUNTS);
        INT tabStop = 46;
        SendMessageW(hCounts, EM_SETTABSTOPS, 1, reinterpret_cast<LPARAM>(&tabStop));

        // ---- 右侧栏：几何属性 + 名称/MoveTo + 外观与变换（坐标统一由 LayoutControls 排布） ----
        MakeCtrl(L"STATIC", L"几何属性信息", 0, 0, 0, 0, 0, 2201, true);
        MakeCtrl(L"EDIT", L"", WS_BORDER | ES_MULTILINE | ES_READONLY, 0, 0, 0, 0, IDC_PROP_INFO);

        MakeCtrl(L"STATIC", L"名称与坐标定位 (MoveTo)", 0, 0, 0, 0, 0, 2202, true);
        MakeCtrl(L"STATIC", L"名称：", 0, 0, 0, 0, 0, 2203);
        MakeCtrl(L"EDIT", L"", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 0, 0, IDC_EDIT_NAME);
        MakeCtrl(L"STATIC", L"X：", 0, 0, 0, 0, 0, 2204);
        MakeCtrl(L"EDIT", L"", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 0, 0, IDC_EDIT_X);
        MakeCtrl(L"STATIC", L"Y：", 0, 0, 0, 0, 0, 2205);
        MakeCtrl(L"EDIT", L"", WS_BORDER | ES_AUTOHSCROLL, 0, 0, 0, 0, IDC_EDIT_Y);
        MakeCtrl(L"BUTTON", L"应用名称与定位", 0, 0, 0, 0, 0, IDC_BTN_APPLY_POS);

        MakeCtrl(L"STATIC", L"外观与变换", 0, 0, 0, 0, 0, 2206, true);
        MakeCtrl(L"STATIC", L"颜色：", 0, 0, 0, 0, 0, 2207);
        MakeCtrl(L"STATIC", L"", WS_BORDER | SS_NOTIFY, 0, 0, 0, 0, IDC_COLOR_PREVIEW);
        MakeCtrl(L"BUTTON", L"选择颜色...", 0, 0, 0, 0, 0, IDC_BTN_COLOR);

        MakeCtrl(L"STATIC", L"线宽：", 0, 0, 0, 0, 0, 2208);
        HWND cbW = MakeCtrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST, 0, 0, 0, 0, IDC_COMBO_WIDTH);
        for (double w : kWidthOptions) {
            std::wstring lbl = Fmt(w, 1) + L" px";
            SendMessageW(cbW, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(lbl.c_str()));
        }
        SendMessageW(cbW, CB_SETCURSEL, 1, 0);

        MakeCtrl(L"STATIC", L"线型：", 0, 0, 0, 0, 0, 2209);
        HWND cbS = MakeCtrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST, 0, 0, 0, 0, IDC_COMBO_STYLE);
        const wchar_t* styles[] = {L"实线", L"虚线", L"点线", L"点划线"};
        for (const wchar_t* st : styles) SendMessageW(cbS, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(st));
        SendMessageW(cbS, CB_SETCURSEL, 0, 0);

        MakeCtrl(L"BUTTON", L"逆时针 -15°", 0, 0, 0, 0, 0, IDC_BTN_ROTCCW);
        MakeCtrl(L"BUTTON", L"顺时针 +15°", 0, 0, 0, 0, 0, IDC_BTN_ROTCW);
        MakeCtrl(L"BUTTON", L"复制图形", 0, 0, 0, 0, 0, IDC_BTN_DUP);
        MakeCtrl(L"BUTTON", L"删除所选", 0, 0, 0, 0, 0, IDC_BTN_DEL);

        LayoutControls();
    }

    RECT CanvasRect() const {
        RECT rc{};
        GetClientRect(hwnd_, &rc);
        return {kLeftW + kCanvasPad, kCanvasPad,
                std::max(kLeftW + 200, static_cast<int>(rc.right) - kRightW - kCanvasPad),
                std::max(200, static_cast<int>(rc.bottom) - kStatusH - kCanvasPad)};
    }

    void LayoutControls() {
        RECT rc{};
        GetClientRect(hwnd_, &rc);
        int cw = rc.right - rc.left;
        int ch = rc.bottom - rc.top;

        // 左侧列表与统计框随窗口高度自适应
        int statsH = 92;
        int statsY = std::max(380, ch - kStatusH - statsH - 12);
        int listH = std::max(110, statsY - 26 - 232 - 10);
        MoveWindow(GetDlgItem(hwnd_, IDC_LIST_SHAPES), 12, 232, 190, listH, TRUE);
        MoveWindow(GetDlgItem(hwnd_, IDC_LBL_COUNTS), 12, statsY - 24, 190, 20, TRUE);
        MoveWindow(GetDlgItem(hwnd_, IDC_STATIC_COUNTS), 12, statsY, 190, statsH, TRUE);

        // 右侧属性区靠右排布
        int rx = cw - kRightW + 12;
        auto mv = [&](int id, int x, int y, int w, int h) {
            if (HWND c = GetDlgItem(hwnd_, id)) MoveWindow(c, x, y, w, h, TRUE);
        };
        mv(2201, rx, 10, 240, 20);
        mv(IDC_PROP_INFO, rx, 34, 240, 146);

        mv(2202, rx, 192, 240, 20);
        mv(2203, rx, 218, 44, 22);
        mv(IDC_EDIT_NAME, rx + 46, 215, 194, 24);
        mv(2204, rx, 250, 24, 22);
        mv(IDC_EDIT_X, rx + 26, 247, 88, 24);
        mv(2205, rx + 124, 250, 24, 22);
        mv(IDC_EDIT_Y, rx + 150, 247, 90, 24);
        mv(IDC_BTN_APPLY_POS, rx, 280, 240, 28);

        mv(2206, rx, 322, 240, 20);
        mv(2207, rx, 349, 44, 22);
        mv(IDC_COLOR_PREVIEW, rx + 46, 347, 50, 24);
        mv(IDC_BTN_COLOR, rx + 104, 346, 136, 26);

        mv(2208, rx, 384, 44, 22);
        mv(IDC_COMBO_WIDTH, rx + 46, 380, 194, 180);
        mv(2209, rx, 418, 44, 22);
        mv(IDC_COMBO_STYLE, rx + 46, 414, 194, 160);

        mv(IDC_BTN_ROTCCW, rx, 456, 116, 28);
        mv(IDC_BTN_ROTCW,  rx + 124, 456, 116, 28);
        mv(IDC_BTN_DUP,    rx, 492, 116, 28);
        mv(IDC_BTN_DEL,    rx + 124, 492, 116, 28);
    }

    void LoadDemoShapes() {
        doc_.Clear();
        doc_.ClearUndo();
        doc_.AddShape(std::make_unique<sh::Segment>(sh::PointD{65, 560}, sh::PointD{300, 560}, L"线段 1", sh::RgbColor{45, 65, 95}, 3.0, sh::LineStyle::Solid));
        doc_.AddShape(std::make_unique<sh::Polyline>(std::vector<sh::PointD>{{65, 495}, {120, 415}, {175, 495}, {230, 415}, {290, 495}}, L"折线 2", sh::RgbColor{192, 72, 92}, 3.0, sh::LineStyle::Solid));
        doc_.AddShape(std::make_unique<sh::Triangle>(std::array<sh::PointD, 3>{{{95, 315}, {285, 315}, {190, 120}}}, L"三角形 3", sh::RgbColor{210, 92, 58}, 2.5, sh::LineStyle::Solid));
        std::vector<sh::PointD> hex;
        for (int i = 0; i < 6; ++i) {
            double a = (-90.0 + i * 60.0) * sh::kPi / 180.0;
            hex.push_back({405.0 + 78.0 * std::cos(a), 440.0 + 78.0 * std::sin(a)});
        }
        doc_.AddShape(std::make_unique<sh::Polygon>(hex, L"六边形 4", sh::RgbColor{108, 86, 178}, 2.5, sh::LineStyle::Solid));
        doc_.AddShape(std::make_unique<sh::Rectangle>(sh::PointD{625, 440}, 175, 115, L"矩形 5", sh::RgbColor{43, 108, 176}, 2.5, sh::LineStyle::Solid, -8.0));
        doc_.AddShape(std::make_unique<sh::Ellipse>(sh::PointD{560, 210}, 145, 52, L"椭圆 6", sh::RgbColor{196, 134, 20}, 2.5, sh::LineStyle::Dash, -22.0));
        doc_.AddShape(std::make_unique<sh::Circle>(sh::PointD{560, 210}, 88, L"圆形 7", sh::RgbColor{14, 140, 128}, 3.0, sh::LineStyle::Solid));
        selectedId_ = 7;
        dirty_ = false;
        currentPath_.clear();
        RefreshAllUi();
    }

    void UpdateTitle() {
        std::wstring file = currentPath_.empty() ? L"未命名.shp" : currentPath_.substr(currentPath_.find_last_of(L"\\/") + 1);
        std::wstring title = L"二维图形绘制和信息显示系统 - " + file + (dirty_ ? L" *" : L"");
        SetWindowTextW(hwnd_, title.c_str());
    }

    void RefreshColorPreview(const sh::RgbColor& c) {
        if (hColorBrush_) DeleteObject(hColorBrush_);
        hColorBrush_ = CreateSolidBrush(RGB(c.r, c.g, c.b));
        InvalidateRect(GetDlgItem(hwnd_, IDC_COLOR_PREVIEW), nullptr, TRUE);
    }

    void RefreshAllUi() {
        syncingUi_ = true;
        // 1. 刷新对象列表（最新创建在最上方）
        HWND lb = GetDlgItem(hwnd_, IDC_LIST_SHAPES);
        SendMessageW(lb, LB_RESETCONTENT, 0, 0);
        const auto& list = doc_.GetShapes();
        int selIdx = -1;
        for (int i = static_cast<int>(list.size()) - 1; i >= 0; --i) {
            const sh::Shape* s = list[i].get();
            std::wstring item = L"[" + std::to_wstring(s->GetId()) + L"] " + s->GetName() + L" (" + sh::ShapeTypeName(s->GetType()) + L")";
            int idx = static_cast<int>(SendMessageW(lb, LB_ADDSTRING, 0, reinterpret_cast<LPARAM>(item.c_str())));
            SendMessageW(lb, LB_SETITEMDATA, idx, static_cast<LPARAM>(s->GetId()));
            if (s->GetId() == selectedId_) selIdx = idx;
        }
        if (selIdx >= 0) SendMessageW(lb, LB_SETCURSEL, selIdx, 0);

        // 2. 刷新静态实例计数面板
        std::wostringstream cs;
        cs << L"线段: " << sh::Segment::InstanceCount() << L"\t折线: " << sh::Polyline::InstanceCount() << L"\r\n"
           << L"三角形: " << sh::Triangle::InstanceCount() << L"\t矩形: " << sh::Rectangle::InstanceCount() << L"\r\n"
           << L"多边形: " << sh::Polygon::InstanceCount() << L"\t圆: " << sh::Circle::InstanceCount() << L"\r\n"
           << L"椭圆: " << sh::Ellipse::InstanceCount() << L"\t合计: " << doc_.Count();
        SetWindowTextW(GetDlgItem(hwnd_, IDC_STATIC_COUNTS), cs.str().c_str());

        // 3. 刷新右侧属性面板
        const sh::Shape* s = doc_.Find(selectedId_);
        if (s) {
            curColor_ = s->GetColor();
            curWidth_ = s->GetLineWidth();
            curStyle_ = s->GetLineStyle();
            const sh::RectD b = s->GetBounds();
            std::wostringstream ps;
            ps << L"图形类型：" << sh::ShapeTypeName(s->GetType()) << L"\r\n";
            if (s->HasArea()) {
                ps << L"面积：" << Fmt(s->Area()) << L" px²\r\n"
                   << L"周长：" << Fmt(s->Length()) << L" px\r\n";
            } else {
                ps << L"长度：" << Fmt(s->Length()) << L" px\r\n"
                   << L"面积：无（线性图形）\r\n";
            }
            ps << L"顶点数：" << s->GetPointCount() << L"    旋转角：" << Fmt(s->GetRotation(), 1) << L"°\r\n"
               << L"包围盒：" << Fmt(b.width, 1) << L" × " << Fmt(b.height, 1) << L" px";
            SetWindowTextW(GetDlgItem(hwnd_, IDC_PROP_INFO), ps.str().c_str());
            SetWindowTextW(GetDlgItem(hwnd_, IDC_EDIT_NAME), s->GetName().c_str());
            SetWindowTextW(GetDlgItem(hwnd_, IDC_EDIT_X), Fmt(b.x, 1).c_str());
            SetWindowTextW(GetDlgItem(hwnd_, IDC_EDIT_Y), Fmt(b.y, 1).c_str());
        } else {
            SetWindowTextW(GetDlgItem(hwnd_, IDC_PROP_INFO), L"未选择图形。\r\n\r\n在画布上点击图形或从左侧列表选择后，可在此查看与修改属性。");
            SetWindowTextW(GetDlgItem(hwnd_, IDC_EDIT_NAME), L"");
            SetWindowTextW(GetDlgItem(hwnd_, IDC_EDIT_X), L"");
            SetWindowTextW(GetDlgItem(hwnd_, IDC_EDIT_Y), L"");
        }

        RefreshColorPreview(curColor_);
        // 同步线宽与线型下拉框
        int wIdx = 1;
        for (int i = 0; i < 6; ++i) {
            if (std::fabs(kWidthOptions[i] - curWidth_) < 0.51) { wIdx = i; break; }
        }
        SendDlgItemMessageW(hwnd_, IDC_COMBO_WIDTH, CB_SETCURSEL, wIdx, 0);
        SendDlgItemMessageW(hwnd_, IDC_COMBO_STYLE, CB_SETCURSEL, static_cast<int>(curStyle_), 0);
        EnableMenuItem(hMenu_, IDM_EDIT_UNDO, MF_BYCOMMAND | (doc_.CanUndo() ? MF_ENABLED : MF_GRAYED));

        syncingUi_ = false;
        UpdateTitle();
        InvalidateCanvasAndStatus();
    }

    void InvalidateCanvasAndStatus() {
        RECT cr = CanvasRect();
        InvalidateRect(hwnd_, &cr, FALSE);
        RECT rc{};
        GetClientRect(hwnd_, &rc);
        RECT sb{0, rc.bottom - kStatusH, rc.right, rc.bottom};
        InvalidateRect(hwnd_, &sb, FALSE);
    }

    void SetTool(Tool t) {
        tool_ = t;
        draft_.clear();
        dragCreating_ = false;
        for (int i = 0; i < 8; ++i) {
            SendDlgItemMessageW(hwnd_, IDC_TOOL_BASE + i, BM_SETCHECK, (i == static_cast<int>(t) ? BST_CHECKED : BST_UNCHECKED), 0);
        }
        switch (t) {
            case Tool::Select:   statusHint_ = L"选择模式：单击选中图形，拖动可移动位置"; break;
            case Tool::Segment:
            case Tool::Rectangle:
            case Tool::Circle:
            case Tool::Ellipse:  statusHint_ = L"绘图模式：在画布上按住鼠标左键拖动创建图形"; break;
            case Tool::Triangle: statusHint_ = L"三角形：在画布上依次单击 3 个顶点完成创建"; break;
            case Tool::Polyline: statusHint_ = L"折线：逐点单击添加顶点，双击或按 Enter 结束"; break;
            case Tool::Polygon:  statusHint_ = L"多边形：逐点单击添加顶点，双击、按 Enter 或点回起点闭合"; break;
        }
        SetFocus(hwnd_);
        InvalidateCanvasAndStatus();
    }

    bool ConfirmUnsaved() {
        if (!dirty_) return true;
        int res = MessageBoxW(hwnd_, L"当前画布有未保存的更改，是否先保存？", L"提示", MB_YESNOCANCEL | MB_ICONQUESTION);
        if (res == IDCANCEL) return false;
        if (res == IDYES) return DoSave(false);
        return true;
    }

    bool DoSave(bool saveAs) {
        std::wstring path = currentPath_;
        if (saveAs || path.empty()) {
            wchar_t buf[1024] = L"我的图形.shp";
            if (!currentPath_.empty()) {
                size_t n = std::min<size_t>(currentPath_.size(), 1023);
                std::copy_n(currentPath_.c_str(), n, buf);
                buf[n] = L'\0';
            }
            OPENFILENAMEW ofn{};
            ofn.lStructSize = sizeof(ofn);
            ofn.hwndOwner = hwnd_;
            ofn.lpstrFilter = L"二维图形文件 (*.shp)\0*.shp\0文本文件 (*.txt)\0*.txt\0所有文件 (*.*)\0*.*\0\0";
            ofn.lpstrFile = buf;
            ofn.nMaxFile = 1024;
            ofn.lpstrDefExt = L"shp";
            ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST;
            if (!GetSaveFileNameW(&ofn)) return false;
            path = buf;
        }
        std::wstring err;
        if (!doc_.SaveToFile(path, err)) {
            MessageBoxW(hwnd_, err.c_str(), L"保存失败", MB_OK | MB_ICONERROR);
            return false;
        }
        currentPath_ = path;
        dirty_ = false;
        statusHint_ = L"保存成功：" + path;
        RefreshAllUi();
        return true;
    }

    void DoOpen() {
        if (!ConfirmUnsaved()) return;
        wchar_t buf[1024] = {};
        OPENFILENAMEW ofn{};
        ofn.lStructSize = sizeof(ofn);
        ofn.hwndOwner = hwnd_;
        ofn.lpstrFilter = L"二维图形文件 (*.shp;*.txt)\0*.shp;*.txt\0所有文件 (*.*)\0*.*\0\0";
        ofn.lpstrFile = buf;
        ofn.nMaxFile = 1024;
        ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
        if (!GetOpenFileNameW(&ofn)) return;

        std::wstring err;
        if (!doc_.LoadFromFile(buf, err)) {
            MessageBoxW(hwnd_, (L"读取失败：" + err).c_str(), L"打开失败", MB_OK | MB_ICONERROR);
            return;
        }
        currentPath_ = buf;
        dirty_ = false;
        selectedId_ = doc_.GetShapes().empty() ? 0 : doc_.GetShapes().back()->GetId();
        statusHint_ = L"已加载文档，共 " + std::to_wstring(doc_.Count()) + L" 个图形";
        RefreshAllUi();
    }

    void AddNewShape(std::unique_ptr<sh::Shape> shape) {
        if (!shape) return;
        doc_.RecordUndo();
        selectedId_ = doc_.AddShape(std::move(shape));
        dirty_ = true;
        if (const sh::Shape* s = doc_.Find(selectedId_)) {
            statusHint_ = L"已创建 " + s->GetName();
        }
        RefreshAllUi();
    }

    void FinishMultiPointDraft() {
        if (draft_.empty()) return;
        try {
            if (tool_ == Tool::Polyline && draft_.size() >= 2) {
                auto s = std::make_unique<sh::Polyline>(draft_, L"", curColor_, curWidth_, curStyle_);
                draft_.clear();
                AddNewShape(std::move(s));
            } else if (tool_ == Tool::Triangle && draft_.size() == 3) {
                auto s = std::make_unique<sh::Triangle>(std::array<sh::PointD, 3>{draft_[0], draft_[1], draft_[2]}, L"", curColor_, curWidth_, curStyle_);
                draft_.clear();
                AddNewShape(std::move(s));
            } else if (tool_ == Tool::Polygon && draft_.size() >= 3) {
                auto s = std::make_unique<sh::Polygon>(draft_, L"", curColor_, curWidth_, curStyle_);
                draft_.clear();
                AddNewShape(std::move(s));
            }
        } catch (const std::exception&) {
            MessageBoxW(hwnd_, L"图形顶点无效（如三点共线或面积为 0），请重新绘制。", L"提示", MB_OK | MB_ICONWARNING);
            draft_.clear();
            InvalidateCanvasAndStatus();
        }
    }

    // ---------------- GDI+ 双缓冲画布渲染 ----------------
    void DrawShape(gp::Graphics& g, const sh::Shape& s, int ox, int oy) {
        gp::Pen pen(ToGdip(s.GetColor()), static_cast<float>(s.GetLineWidth()));
        SetupPen(pen, s.GetLineStyle());
        gp::SolidBrush fill(SoftFill(s.GetColor()));
        auto P = [&](const sh::PointD& p) { return gp::PointF(static_cast<float>(ox + p.x), static_cast<float>(oy + p.y)); };

        switch (s.GetType()) {
            case sh::ShapeType::Segment:
            case sh::ShapeType::Polyline: {
                const auto& pts = static_cast<const sh::LineShape&>(s).GetPoints();
                std::vector<gp::PointF> gpPts;
                for (const auto& pt : pts) gpPts.push_back(P(pt));
                g.DrawLines(&pen, gpPts.data(), static_cast<INT>(gpPts.size()));
                gp::SolidBrush dot(ToGdip(s.GetColor()));
                for (const auto& pt : gpPts) g.FillEllipse(&dot, pt.X - 3.0f, pt.Y - 3.0f, 6.0f, 6.0f);
                break;
            }
            case sh::ShapeType::Triangle: {
                const auto& v = static_cast<const sh::Triangle&>(s).GetVertices();
                gp::PointF pts[3] = {P(v[0]), P(v[1]), P(v[2])};
                g.FillPolygon(&fill, pts, 3);
                g.DrawPolygon(&pen, pts, 3);
                break;
            }
            case sh::ShapeType::Rectangle: {
                const auto c = static_cast<const sh::Rectangle&>(s).GetCorners();
                gp::PointF pts[4] = {P(c[0]), P(c[1]), P(c[2]), P(c[3])};
                g.FillPolygon(&fill, pts, 4);
                g.DrawPolygon(&pen, pts, 4);
                break;
            }
            case sh::ShapeType::Polygon: {
                const auto& v = static_cast<const sh::Polygon&>(s).GetVertices();
                std::vector<gp::PointF> pts;
                for (const auto& pt : v) pts.push_back(P(pt));
                g.FillPolygon(&fill, pts.data(), static_cast<INT>(pts.size()));
                g.DrawPolygon(&pen, pts.data(), static_cast<INT>(pts.size()));
                break;
            }
            case sh::ShapeType::Circle: {
                const auto& ci = static_cast<const sh::Circle&>(s);
                gp::PointF c = P(ci.GetCenter());
                float r = static_cast<float>(ci.GetRadius());
                g.FillEllipse(&fill, c.X - r, c.Y - r, r * 2, r * 2);
                g.DrawEllipse(&pen, c.X - r, c.Y - r, r * 2, r * 2);
                break;
            }
            case sh::ShapeType::Ellipse: {
                const auto& el = static_cast<const sh::Ellipse&>(s);
                gp::PointF c = P(el.GetCenter());
                float rx = static_cast<float>(el.GetRadiusX()), ry = static_cast<float>(el.GetRadiusY());
                gp::GraphicsState st = g.Save();
                g.TranslateTransform(c.X, c.Y);
                g.RotateTransform(static_cast<float>(el.GetRotation()));
                g.FillEllipse(&fill, -rx, -ry, rx * 2, ry * 2);
                g.DrawEllipse(&pen, -rx, -ry, rx * 2, ry * 2);
                g.Restore(st);
                break;
            }
        }
    }

    void DrawCanvasLabel(gp::Graphics& g, const sh::Shape& s, const RECT& cr) {
        const sh::RectD b = s.GetBounds();
        float x = static_cast<float>(cr.left + b.x);
        float y = static_cast<float>(cr.top + b.y);
        float bw = static_cast<float>(b.width);
        float bh = static_cast<float>(b.height);

        std::wstring line1 = s.GetName();
        std::wstring line2 = s.HasArea()
            ? (L"面积 " + Fmt(s.Area(), 1) + L"  周长 " + Fmt(s.Length(), 1))
            : (L"长度 " + Fmt(s.Length(), 1) + L"  顶点 " + std::to_wstring(s.GetPointCount()));

        const float cardW = 176.0f, cardH = 42.0f;
        bool putInside = (s.HasArea() && bw > cardW + 16 && bh > cardH + 16);
        float cx = x + (bw - cardW) * 0.5f;
        float cy = putInside ? (y + (bh - cardH) * 0.5f) : (y + bh + 10.0f);
        if (cy + cardH > cr.bottom - 8) cy = y - cardH - 10.0f;
        cx = std::max(static_cast<float>(cr.left + 8), std::min(cx, static_cast<float>(cr.right - cardW - 8)));
        cy = std::max(static_cast<float>(cr.top + 8), std::min(cy, static_cast<float>(cr.bottom - cardH - 8)));

        gp::SolidBrush bg(gp::Color(245, 255, 255, 255));
        gp::Pen border(ToGdip(s.GetColor(), 170), 1.0f);
        g.FillRectangle(&bg, cx, cy, cardW, cardH);
        g.DrawRectangle(&border, cx, cy, cardW, cardH);

        gp::FontFamily fam(L"Microsoft YaHei UI");
        gp::Font fBold(&fam, 11.0f, gp::FontStyleBold, gp::UnitPixel);
        gp::Font fNorm(&fam, 10.5f, gp::FontStyleRegular, gp::UnitPixel);
        gp::SolidBrush ink(gp::Color(255, 27, 54, 93));
        gp::SolidBrush sub(gp::Color(255, 74, 85, 104));
        g.DrawString(line1.c_str(), -1, &fBold, gp::PointF(cx + 8, cy + 5), &ink);
        g.DrawString(line2.c_str(), -1, &fNorm, gp::PointF(cx + 8, cy + 22), &sub);
    }

    void DrawDraftPreview(gp::Graphics& g, int ox, int oy) {
        gp::Pen pen(ToGdip(curColor_), 2.0f);
        pen.SetDashStyle(gp::DashStyleDash);
        auto P = [&](const sh::PointD& p) { return gp::PointF(static_cast<float>(ox + p.x), static_cast<float>(oy + p.y)); };

        // 拖拽创建预览（完整包含线段 / 矩形 / 圆 / 椭圆）
        if (dragCreating_) {
            gp::PointF a = P(dragStart_), b = P(dragCur_);
            if (tool_ == Tool::Segment) {
                g.DrawLine(&pen, a, b);
                gp::SolidBrush dot(ToGdip(curColor_));
                g.FillEllipse(&dot, a.X - 3.5f, a.Y - 3.5f, 7.0f, 7.0f);
                g.FillEllipse(&dot, b.X - 3.5f, b.Y - 3.5f, 7.0f, 7.0f);
            } else if (tool_ == Tool::Rectangle) {
                g.DrawRectangle(&pen, std::min(a.X, b.X), std::min(a.Y, b.Y), std::fabs(b.X - a.X), std::fabs(b.Y - a.Y));
            } else if (tool_ == Tool::Ellipse) {
                g.DrawEllipse(&pen, std::min(a.X, b.X), std::min(a.Y, b.Y), std::fabs(b.X - a.X), std::fabs(b.Y - a.Y));
            } else if (tool_ == Tool::Circle) {
                float r = static_cast<float>(sh::Distance(dragStart_, dragCur_));
                g.DrawEllipse(&pen, a.X - r, a.Y - r, r * 2, r * 2);
                g.DrawLine(&pen, a, b);
            }
            return;
        }
        // 逐点绘制预览（折线 / 三角形 / 多边形）
        if (draft_.empty()) return;
        std::vector<gp::PointF> pts;
        for (const auto& pt : draft_) pts.push_back(P(pt));
        if (mouseInCanvas_) pts.push_back(P(hoverCanvas_));
        if (pts.size() >= 2) g.DrawLines(&pen, pts.data(), static_cast<INT>(pts.size()));
        if ((tool_ == Tool::Polygon || tool_ == Tool::Triangle) && pts.size() >= 3) {
            g.DrawLine(&pen, pts.back(), pts.front());
        }
        gp::SolidBrush dot(ToGdip(curColor_));
        for (const auto& pt : draft_) {
            gp::PointF sp = P(pt);
            g.FillEllipse(&dot, sp.X - 3.5f, sp.Y - 3.5f, 7.0f, 7.0f);
        }
    }

    void OnPaint() {
        PAINTSTRUCT ps{};
        HDC hdc = BeginPaint(hwnd_, &ps);
        RECT rc{};
        GetClientRect(hwnd_, &rc);
        RECT cr = CanvasRect();

        // 1. 仅对画布区域进行双缓冲 GDI+ 绘制，无闪烁且不影响周围原生控件
        int cw = std::max(1, static_cast<int>(cr.right - cr.left));
        int ch = std::max(1, static_cast<int>(cr.bottom - cr.top));
        HDC memDC = CreateCompatibleDC(hdc);
        HBITMAP bmp = CreateCompatibleBitmap(hdc, cw, ch);
        HGDIOBJ oldBmp = SelectObject(memDC, bmp);
        {
            gp::Graphics g(memDC);
            g.SetSmoothingMode(gp::SmoothingModeAntiAlias);
            g.SetTextRenderingHint(gp::TextRenderingHintClearTypeGridFit);

            // 白色画布背景 + 浅灰点阵网格
            gp::SolidBrush white(gp::Color(255, 255, 255, 255));
            g.FillRectangle(&white, 0, 0, cw, ch);
            gp::SolidBrush gridDot(gp::Color(255, 214, 220, 228));
            for (int y = 20; y < ch; y += 20) {
                for (int x = 20; x < cw; x += 20) g.FillRectangle(&gridDot, x, y, 2, 2);
            }

            // 绘制全部图形（坐标系原点即画布左上角）
            for (const auto& ptr : doc_.GetShapes()) DrawShape(g, *ptr, 0, 0);
            DrawDraftPreview(g, 0, 0);

            // 绘制选中虚线框与属性标注
            if (const sh::Shape* sel = doc_.Find(selectedId_)) {
                const sh::RectD b = sel->GetBounds();
                gp::Pen selPen(gp::Color(255, 43, 108, 176), 1.4f);
                selPen.SetDashStyle(gp::DashStyleDash);
                g.DrawRectangle(&selPen, static_cast<float>(b.x - 5), static_cast<float>(b.y - 5),
                                static_cast<float>(std::max(1.0, b.width) + 10), static_cast<float>(std::max(1.0, b.height) + 10));
                if (showLabels_) {
                    RECT localCr{0, 0, cw, ch};
                    DrawCanvasLabel(g, *sel, localCr);
                }
            }

            gp::Pen frame(gp::Color(255, 203, 213, 225), 1.0f);
            g.DrawRectangle(&frame, 0, 0, cw - 1, ch - 1);
        }
        BitBlt(hdc, cr.left, cr.top, cw, ch, memDC, 0, 0, SRCCOPY);
        SelectObject(memDC, oldBmp);
        DeleteObject(bmp);
        DeleteDC(memDC);

        // 2. 绘制底部状态栏
        RECT sb{0, rc.bottom - kStatusH, rc.right, rc.bottom};
        HBRUSH sbBg = CreateSolidBrush(RGB(27, 54, 93));
        FillRect(hdc, &sb, sbBg);
        DeleteObject(sbBg);
        SetBkMode(hdc, TRANSPARENT);
        SetTextColor(hdc, RGB(240, 244, 248));
        HGDIOBJ oldF = SelectObject(hdc, hFont_);
        RECT sbText{12, sb.top + 5, rc.right - 200, sb.bottom};
        DrawTextW(hdc, statusHint_.c_str(), -1, &sbText, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
        if (mouseInCanvas_) {
            std::wstring coord = L"画布坐标  X: " + Fmt(hoverCanvas_.x, 1) + L"   Y: " + Fmt(hoverCanvas_.y, 1);
            RECT sbCoord{rc.right - 210, sb.top + 5, rc.right - 12, sb.bottom};
            DrawTextW(hdc, coord.c_str(), -1, &sbCoord, DT_RIGHT | DT_SINGLELINE);
        }
        SelectObject(hdc, oldF);
        EndPaint(hwnd_, &ps);
    }

    // ---------------- 鼠标与菜单命令响应 ----------------
    bool ScreenToCanvas(int sx, int sy, sh::PointD& out) const {
        RECT cr = CanvasRect();
        if (sx < cr.left || sx > cr.right || sy < cr.top || sy > cr.bottom) return false;
        out = {static_cast<double>(sx - cr.left), static_cast<double>(sy - cr.top)};
        return true;
    }

    sh::PointD ClampToCanvas(int sx, int sy) const {
        RECT cr = CanvasRect();
        double x = std::max(0.0, std::min(static_cast<double>(cr.right - cr.left), static_cast<double>(sx - cr.left)));
        double y = std::max(0.0, std::min(static_cast<double>(cr.bottom - cr.top), static_cast<double>(sy - cr.top)));
        return {x, y};
    }

    void OnLButtonDown(int sx, int sy) {
        sh::PointD pt;
        if (!ScreenToCanvas(sx, sy, pt)) return;
        SetFocus(hwnd_);

        if (tool_ == Tool::Select) {
            sh::Shape* hit = doc_.HitTest(pt, 7.0);
            selectedId_ = hit ? hit->GetId() : 0;
            if (hit) {
                undoBeforeDrag_ = doc_.Serialize();
                dragMoving_ = true;
                dragChanged_ = false;
                lastMouse_ = pt;
                SetCapture(hwnd_);
                statusHint_ = L"已选中 " + hit->GetName() + L"，拖动鼠标可移动位置";
            } else {
                statusHint_ = L"未选中图形";
            }
            RefreshAllUi();
            return;
        }

        if (tool_ == Tool::Segment || tool_ == Tool::Rectangle || tool_ == Tool::Circle || tool_ == Tool::Ellipse) {
            dragCreating_ = true;
            dragStart_ = dragCur_ = pt;
            SetCapture(hwnd_);
            InvalidateCanvasAndStatus();
        } else if (tool_ == Tool::Triangle) {
            draft_.push_back(pt);
            if (draft_.size() == 3) FinishMultiPointDraft();
            InvalidateCanvasAndStatus();
        } else if (tool_ == Tool::Polyline) {
            draft_.push_back(pt);
            InvalidateCanvasAndStatus();
        } else if (tool_ == Tool::Polygon) {
            if (draft_.size() >= 3 && sh::Distance(draft_.front(), pt) < 10.0) {
                FinishMultiPointDraft();
                return;
            }
            draft_.push_back(pt);
            InvalidateCanvasAndStatus();
        }
    }

    void OnMouseMove(int sx, int sy) {
        sh::PointD pt;
        mouseInCanvas_ = ScreenToCanvas(sx, sy, pt);
        if (mouseInCanvas_) hoverCanvas_ = pt;

        if (dragCreating_) {
            dragCur_ = ClampToCanvas(sx, sy);
            InvalidateCanvasAndStatus();
        } else if (dragMoving_) {
            if (sh::Shape* s = doc_.Find(selectedId_)) {
                sh::PointD cur = ClampToCanvas(sx, sy);
                double dx = cur.x - lastMouse_.x, dy = cur.y - lastMouse_.y;
                if (std::fabs(dx) > 0.1 || std::fabs(dy) > 0.1) {
                    s->Move(dx, dy);
                    lastMouse_ = cur;
                    dragChanged_ = true;
                    const sh::RectD b = s->GetBounds();
                    syncingUi_ = true;
                    SetWindowTextW(GetDlgItem(hwnd_, IDC_EDIT_X), Fmt(b.x, 1).c_str());
                    SetWindowTextW(GetDlgItem(hwnd_, IDC_EDIT_Y), Fmt(b.y, 1).c_str());
                    syncingUi_ = false;
                    InvalidateCanvasAndStatus();
                }
            }
        } else if (mouseInCanvas_ || !draft_.empty()) {
            InvalidateCanvasAndStatus();
        }
    }

    void OnLButtonUp(int sx, int sy) {
        if (dragCreating_) {
            dragCur_ = ClampToCanvas(sx, sy);
            dragCreating_ = false;
            ReleaseCapture();
            try {
                const sh::PointD a = dragStart_, b = dragCur_;
                if (tool_ == Tool::Segment && sh::Distance(a, b) >= 5.0) {
                    AddNewShape(std::make_unique<sh::Segment>(a, b, L"", curColor_, curWidth_, curStyle_));
                } else if (tool_ == Tool::Rectangle && std::fabs(b.x - a.x) >= 5.0 && std::fabs(b.y - a.y) >= 5.0) {
                    AddNewShape(std::make_unique<sh::Rectangle>(sh::PointD{(a.x + b.x) * 0.5, (a.y + b.y) * 0.5},
                                std::fabs(b.x - a.x), std::fabs(b.y - a.y), L"", curColor_, curWidth_, curStyle_));
                } else if (tool_ == Tool::Circle && sh::Distance(a, b) >= 5.0) {
                    AddNewShape(std::make_unique<sh::Circle>(a, sh::Distance(a, b), L"", curColor_, curWidth_, curStyle_));
                } else if (tool_ == Tool::Ellipse && std::fabs(b.x - a.x) >= 5.0 && std::fabs(b.y - a.y) >= 5.0) {
                    AddNewShape(std::make_unique<sh::Ellipse>(sh::PointD{(a.x + b.x) * 0.5, (a.y + b.y) * 0.5},
                                std::fabs(b.x - a.x) * 0.5, std::fabs(b.y - a.y) * 0.5, L"", curColor_, curWidth_, curStyle_));
                }
            } catch (...) {}
            InvalidateCanvasAndStatus();
        } else if (dragMoving_) {
            dragMoving_ = false;
            ReleaseCapture();
            if (dragChanged_) {
                doc_.PushUndoSnapshot(std::move(undoBeforeDrag_));
                dirty_ = true;
                statusHint_ = L"已移动图形位置";
                RefreshAllUi();
            }
        }
    }

    void OnCommand(int id, int code) {
        if (syncingUi_) return;

        if (id >= IDC_TOOL_BASE && id <= IDC_TOOL_BASE + 7) {
            SetTool(static_cast<Tool>(id - IDC_TOOL_BASE));
            return;
        }
        if (id >= IDM_DRAW_SELECT && id <= IDM_DRAW_ELLIPSE) {
            SetTool(static_cast<Tool>(id - IDM_DRAW_SELECT));
            return;
        }

        switch (id) {
            case IDM_FILE_NEW:
                if (ConfirmUnsaved()) {
                    doc_.Clear(); doc_.ClearUndo(); selectedId_ = 0; currentPath_.clear(); dirty_ = false;
                    statusHint_ = L"已新建空白画布";
                    RefreshAllUi();
                }
                break;
            case IDM_FILE_OPEN:   DoOpen(); break;
            case IDM_FILE_SAVE:   DoSave(false); break;
            case IDM_FILE_SAVEAS: DoSave(true); break;
            case IDM_FILE_EXIT:   SendMessageW(hwnd_, WM_CLOSE, 0, 0); break;

            case IDM_DRAW_DIALOG:
            case IDC_BTN_DIALOG: {
                NewShapeDialog dlg;
                dlg.hInst = hInst_; dlg.hFont = hFont_;
                dlg.color = curColor_; dlg.lineWidth = curWidth_; dlg.lineStyle = curStyle_;
                int defType = (tool_ == Tool::Select) ? 5 : (static_cast<int>(tool_) - 1);
                if (auto created = dlg.Show(hwnd_, defType)) AddNewShape(std::move(created));
                break;
            }

            case IDC_LIST_SHAPES:
                if (code == LBN_SELCHANGE) {
                    int idx = static_cast<int>(SendDlgItemMessageW(hwnd_, IDC_LIST_SHAPES, LB_GETCURSEL, 0, 0));
                    if (idx >= 0) {
                        selectedId_ = static_cast<int>(SendDlgItemMessageW(hwnd_, IDC_LIST_SHAPES, LB_GETITEMDATA, idx, 0));
                        RefreshAllUi();
                    }
                }
                break;

            case IDC_BTN_APPLY_POS:
                if (sh::Shape* s = doc_.Find(selectedId_)) {
                    std::wstring newName = GetWindowTextStr(GetDlgItem(hwnd_, IDC_EDIT_NAME));
                    double nx = 0, ny = 0;
                    if (!ParseDouble(GetWindowTextStr(GetDlgItem(hwnd_, IDC_EDIT_X)), nx) ||
                        !ParseDouble(GetWindowTextStr(GetDlgItem(hwnd_, IDC_EDIT_Y)), ny)) {
                        MessageBoxW(hwnd_, L"请输入有效的 X、Y 数值坐标。", L"提示", MB_OK | MB_ICONWARNING);
                        break;
                    }
                    doc_.RecordUndo();
                    if (!newName.empty()) s->SetName(newName);
                    s->MoveTo(nx, ny);
                    dirty_ = true;
                    statusHint_ = L"已更新名称并定位到 (" + Fmt(nx, 1) + L", " + Fmt(ny, 1) + L")";
                    RefreshAllUi();
                }
                break;

            case IDC_BTN_COLOR:
            case IDC_COLOR_PREVIEW: {
                static COLORREF customColors[16] = {
                    RGB(27, 54, 93), RGB(14, 140, 128), RGB(210, 92, 58), RGB(43, 108, 176),
                    RGB(108, 86, 178), RGB(196, 134, 20), RGB(192, 72, 92), RGB(74, 85, 104)};
                CHOOSECOLORW cc{};
                cc.lStructSize = sizeof(cc);
                cc.hwndOwner = hwnd_;
                cc.lpCustColors = customColors;
                cc.rgbResult = RGB(curColor_.r, curColor_.g, curColor_.b);
                cc.Flags = CC_FULLOPEN | CC_RGBINIT;
                if (ChooseColorW(&cc)) {
                    curColor_ = {GetRValue(cc.rgbResult), GetGValue(cc.rgbResult), GetBValue(cc.rgbResult)};
                    if (sh::Shape* s = doc_.Find(selectedId_)) {
                        doc_.RecordUndo();
                        s->SetColor(curColor_);
                        dirty_ = true;
                        statusHint_ = L"已修改图形颜色";
                    }
                    RefreshAllUi();
                }
                break;
            }

            case IDC_COMBO_WIDTH:
                if (code == CBN_SELCHANGE) {
                    int idx = static_cast<int>(SendDlgItemMessageW(hwnd_, IDC_COMBO_WIDTH, CB_GETCURSEL, 0, 0));
                    if (idx >= 0 && idx < 6) {
                        curWidth_ = kWidthOptions[idx];
                        if (sh::Shape* s = doc_.Find(selectedId_)) {
                            doc_.RecordUndo();
                            s->SetLineWidth(curWidth_);
                            dirty_ = true;
                            statusHint_ = L"已修改线宽";
                            RefreshAllUi();
                        }
                    }
                }
                break;

            case IDC_COMBO_STYLE:
                if (code == CBN_SELCHANGE) {
                    int idx = static_cast<int>(SendDlgItemMessageW(hwnd_, IDC_COMBO_STYLE, CB_GETCURSEL, 0, 0));
                    if (idx >= 0 && idx < 4) {
                        curStyle_ = static_cast<sh::LineStyle>(idx);
                        if (sh::Shape* s = doc_.Find(selectedId_)) {
                            doc_.RecordUndo();
                            s->SetLineStyle(curStyle_);
                            dirty_ = true;
                            statusHint_ = L"已修改线型";
                            RefreshAllUi();
                        }
                    }
                }
                break;

            case IDM_EDIT_ROTCW:
            case IDC_BTN_ROTCW:
            case IDM_EDIT_ROTCCW:
            case IDC_BTN_ROTCCW:
                if (sh::Shape* s = doc_.Find(selectedId_)) {
                    double deg = (id == IDM_EDIT_ROTCW || id == IDC_BTN_ROTCW) ? 15.0 : -15.0;
                    doc_.RecordUndo();
                    s->Rotate(deg);
                    dirty_ = true;
                    statusHint_ = L"已旋转图形，当前角度 " + Fmt(s->GetRotation(), 1) + L"°";
                    RefreshAllUi();
                }
                break;

            case IDM_EDIT_DUP:
            case IDC_BTN_DUP:
                if (sh::Shape* s = doc_.Find(selectedId_)) {
                    auto copy = s->Clone();
                    copy->SetId(0);
                    copy->SetName(s->GetName() + L" 副本");
                    copy->Move(20.0, 20.0);
                    AddNewShape(std::move(copy));
                }
                break;

            case IDM_EDIT_DEL:
            case IDC_BTN_DEL:
                if (doc_.Find(selectedId_)) {
                    doc_.RecordUndo();
                    doc_.RemoveShape(selectedId_);
                    selectedId_ = 0;
                    dirty_ = true;
                    statusHint_ = L"已删除所选图形";
                    RefreshAllUi();
                }
                break;

            case IDM_EDIT_UNDO:
                if (doc_.Undo()) {
                    if (!doc_.Find(selectedId_)) selectedId_ = 0;
                    dirty_ = true;
                    statusHint_ = L"已撤销上一步操作";
                    RefreshAllUi();
                }
                break;

            case IDM_VIEW_LABELS:
                showLabels_ = !showLabels_;
                CheckMenuItem(hMenu_, IDM_VIEW_LABELS, MF_BYCOMMAND | (showLabels_ ? MF_CHECKED : MF_UNCHECKED));
                InvalidateCanvasAndStatus();
                break;

            case IDM_VIEW_DEMO:
                if (ConfirmUnsaved()) LoadDemoShapes();
                break;
        }
    }

    bool HandleShortcutMessage(WPARAM key) {
        const bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
        HWND focused = GetFocus();
        wchar_t cls[32] = {};
        if (focused) GetClassNameW(focused, cls, 32);
        const bool inWritableEdit = (_wcsicmp(cls, L"Edit") == 0) &&
            ((GetWindowLongW(focused, GWL_STYLE) & ES_READONLY) == 0);

        if (ctrl) {
            if (key == 'N' || key == 'O' || key == 'S') {
                OnKeyDown(key);
                return true;
            }
            if (!inWritableEdit && (key == 'Z' || key == 'R' || key == 'L' || key == 'D')) {
                OnKeyDown(key);
                return true;
            }
            return false;
        }
        if (inWritableEdit) return false;
        if (key == VK_RETURN && !draft_.empty()) { OnKeyDown(key); return true; }
        if (key == VK_ESCAPE) { OnKeyDown(key); return true; }
        if (key == VK_DELETE && selectedId_) { OnKeyDown(key); return true; }
        switch (key) {
            case 'V': case 'S': case 'P': case 'T':
            case 'R': case 'G': case 'C': case 'E':
                OnKeyDown(key);
                return true;
        }
        return false;
    }

    void OnKeyDown(WPARAM key) {
        bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
        if (ctrl) {
            if (key == 'N') OnCommand(IDM_FILE_NEW, 0);
            else if (key == 'O') OnCommand(IDM_FILE_OPEN, 0);
            else if (key == 'S') OnCommand(IDM_FILE_SAVE, 0);
            else if (key == 'Z') OnCommand(IDM_EDIT_UNDO, 0);
            else if (key == 'R') OnCommand(IDM_EDIT_ROTCW, 0);
            else if (key == 'L') OnCommand(IDM_EDIT_ROTCCW, 0);
            else if (key == 'D') OnCommand(IDM_EDIT_DUP, 0);
            return;
        }
        if (key == VK_RETURN && !draft_.empty()) { FinishMultiPointDraft(); return; }
        if (key == VK_ESCAPE) { draft_.clear(); SetTool(Tool::Select); return; }
        if (key == VK_DELETE && selectedId_) { OnCommand(IDM_EDIT_DEL, 0); return; }
        switch (key) {
            case 'V': SetTool(Tool::Select); break;
            case 'S': SetTool(Tool::Segment); break;
            case 'P': SetTool(Tool::Polyline); break;
            case 'T': SetTool(Tool::Triangle); break;
            case 'R': SetTool(Tool::Rectangle); break;
            case 'G': SetTool(Tool::Polygon); break;
            case 'C': SetTool(Tool::Circle); break;
            case 'E': SetTool(Tool::Ellipse); break;
        }
    }

    LRESULT HandleMessage(UINT msg, WPARAM wp, LPARAM lp) {
        switch (msg) {
            case WM_SIZE:
                LayoutControls();
                InvalidateRect(hwnd_, nullptr, TRUE);
                return 0;
            case WM_CTLCOLORSTATIC: {
                HWND ctrl = reinterpret_cast<HWND>(lp);
                int cid = GetDlgCtrlID(ctrl);
                if (cid == IDC_COLOR_PREVIEW && hColorBrush_) return reinterpret_cast<LRESULT>(hColorBrush_);
                HDC dc = reinterpret_cast<HDC>(wp);
                if (cid == IDC_STATIC_COUNTS || cid == IDC_PROP_INFO) {
                    SetBkColor(dc, RGB(255, 255, 255));
                    return reinterpret_cast<LRESULT>(GetStockObject(WHITE_BRUSH));
                }
                SetBkMode(dc, TRANSPARENT);
                return reinterpret_cast<LRESULT>(hPanelBrush_);
            }
            case WM_CAPTURECHANGED:
                if (dragCreating_) {
                    dragCreating_ = false;
                    InvalidateCanvasAndStatus();
                } else if (dragMoving_) {
                    dragMoving_ = false;
                    if (dragChanged_) {
                        doc_.PushUndoSnapshot(std::move(undoBeforeDrag_));
                        dirty_ = true;
                        statusHint_ = L"已移动图形位置";
                        RefreshAllUi();
                    }
                }
                return 0;
            case WM_PAINT:        OnPaint(); return 0;
            case WM_LBUTTONDOWN:  OnLButtonDown(GET_X_LPARAM(lp), GET_Y_LPARAM(lp)); return 0;
            case WM_MOUSEMOVE:    OnMouseMove(GET_X_LPARAM(lp), GET_Y_LPARAM(lp)); return 0;
            case WM_LBUTTONUP:    OnLButtonUp(GET_X_LPARAM(lp), GET_Y_LPARAM(lp)); return 0;
            case WM_LBUTTONDBLCLK:
                if (tool_ == Tool::Polyline || tool_ == Tool::Polygon) FinishMultiPointDraft();
                return 0;
            case WM_COMMAND:      OnCommand(LOWORD(wp), HIWORD(wp)); return 0;
            case WM_KEYDOWN:      OnKeyDown(wp); return 0;
            case WM_GETMINMAXINFO: {
                auto* mm = reinterpret_cast<MINMAXINFO*>(lp);
                mm->ptMinTrackSize.x = 1020;
                mm->ptMinTrackSize.y = 660;
                return 0;
            }
            case WM_CLOSE:
                if (!ConfirmUnsaved()) return 0;
                DestroyWindow(hwnd_);
                return 0;
            case WM_DESTROY:
                PostQuitMessage(0);
                return 0;
        }
        return DefWindowProcW(hwnd_, msg, wp, lp);
    }

    static LRESULT CALLBACK WndProc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
        ShapeStudioApp* app = nullptr;
        if (msg == WM_NCCREATE) {
            app = static_cast<ShapeStudioApp*>(reinterpret_cast<CREATESTRUCTW*>(lp)->lpCreateParams);
            SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(app));
            if (app) app->hwnd_ = h;
        } else {
            app = reinterpret_cast<ShapeStudioApp*>(GetWindowLongPtrW(h, GWLP_USERDATA));
        }
        return app ? app->HandleMessage(msg, wp, lp) : DefWindowProcW(h, msg, wp, lp);
    }
};

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR, int) {
    SetProcessDPIAware();
    Gdiplus::GdiplusStartupInput input;
    ULONG_PTR token = 0;
    if (Gdiplus::GdiplusStartup(&token, &input, nullptr) != Gdiplus::Ok) return 1;

    int code = 0;
    {
        ShapeStudioApp app;
        if (!app.Create(hInst)) {
            MessageBoxW(nullptr, L"窗口初始化失败。", L"错误", MB_OK | MB_ICONERROR);
            code = 2;
        } else {
            code = app.Run();
        }
    }
    Gdiplus::GdiplusShutdown(token);
    return code;
}
