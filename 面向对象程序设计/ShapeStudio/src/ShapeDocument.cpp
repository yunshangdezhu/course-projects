#include "ShapeDocument.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace shapes {

namespace {

// 纯标准 C++ UTF-8 / UTF-16 转换（兼容 MSVC 与 MinGW，核心层不依赖 windows.h）
std::string WideToUtf8(const std::wstring& w) {
    std::string out;
    for (wchar_t ch : w) {
        unsigned int cp = static_cast<unsigned short>(ch);
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

std::wstring Utf8ToWide(const std::string& s) {
    std::wstring out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        unsigned int cp = 0;
        size_t extra = 0;
        if (c < 0x80) { cp = c; extra = 0; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; extra = 1; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; extra = 2; }
        else { ++i; continue; }
        if (i + extra >= s.size()) break;
        for (size_t k = 1; k <= extra; ++k) {
            cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
        }
        out.push_back(static_cast<wchar_t>(cp));
        i += extra + 1;
    }
    return out;
}

std::string Trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string SanitizeName(const std::wstring& name) {
    std::string u8 = WideToUtf8(name);
    for (char& c : u8) {
        if (c == '|' || c == '\r' || c == '\n') c = '_';
    }
    return u8;
}

std::vector<std::string> SplitFields(const std::string& line) {
    std::vector<std::string> fields;
    std::istringstream ss(line);
    std::string item;
    while (std::getline(ss, item, '|')) fields.push_back(Trim(item));
    return fields;
}

void WritePoints(std::ostringstream& out, const PointD* pts, size_t n) {
    out << n;
    for (size_t i = 0; i < n; ++i) out << ' ' << pts[i].x << ' ' << pts[i].y;
}

std::vector<PointD> ReadPoints(std::istringstream& in) {
    size_t n = 0;
    if (!(in >> n) || n > 1000) throw std::runtime_error("顶点数量无效");
    std::vector<PointD> pts(n);
    for (size_t i = 0; i < n; ++i) {
        if (!(in >> pts[i].x >> pts[i].y) || !std::isfinite(pts[i].x) || !std::isfinite(pts[i].y)) {
            throw std::runtime_error("顶点坐标不完整或无效");
        }
    }
    return pts;
}

std::unique_ptr<Shape> ParseShapeLine(const std::string& line) {
    // 文本行格式：TYPE | id | name | r g b | width | style | rotation | geometry...
    const auto f = SplitFields(line);
    if (f.size() != 8) throw std::runtime_error("文件行字段数量不正确");

    const std::string& tag = f[0];
    int id = std::stoi(f[1]);
    if (id <= 0) throw std::runtime_error("图形编号无效");
    std::wstring name = Utf8ToWide(f[2]);

    int r = 0, g = 0, b = 0;
    {
        std::istringstream cs(f[3]);
        if (!(cs >> r >> g >> b) || r < 0 || r > 255 || g < 0 || g > 255 || b < 0 || b > 255) {
            throw std::runtime_error("颜色数值无效");
        }
    }
    RgbColor color{static_cast<unsigned char>(r), static_cast<unsigned char>(g), static_cast<unsigned char>(b)};
    double width = std::stod(f[4]);
    if (!std::isfinite(width)) throw std::runtime_error("线宽数值无效");
    int styleInt = std::stoi(f[5]);
    if (styleInt < 0 || styleInt > 3) throw std::runtime_error("线型编号无效");
    LineStyle style = static_cast<LineStyle>(styleInt);
    double rot = std::stod(f[6]);
    if (!std::isfinite(rot)) throw std::runtime_error("旋转角度无效");

    std::istringstream gs(f[7]);
    std::unique_ptr<Shape> shape;
    if (tag == "SEGMENT") {
        auto pts = ReadPoints(gs);
        if (pts.size() != 2) throw std::runtime_error("线段需要 2 个顶点");
        shape = std::make_unique<Segment>(pts[0], pts[1], name, color, width, style);
    } else if (tag == "POLYLINE") {
        shape = std::make_unique<Polyline>(ReadPoints(gs), name, color, width, style);
    } else if (tag == "TRIANGLE") {
        auto pts = ReadPoints(gs);
        if (pts.size() != 3) throw std::runtime_error("三角形需要 3 个顶点");
        shape = std::make_unique<Triangle>(std::array<PointD, 3>{pts[0], pts[1], pts[2]}, name, color, width, style);
    } else if (tag == "POLYGON") {
        shape = std::make_unique<Polygon>(ReadPoints(gs), name, color, width, style);
    } else if (tag == "RECTANGLE") {
        double cx, cy, w, h;
        if (!(gs >> cx >> cy >> w >> h) || !std::isfinite(cx) || !std::isfinite(cy) ||
            !std::isfinite(w) || !std::isfinite(h)) {
            throw std::runtime_error("矩形参数不完整或无效");
        }
        shape = std::make_unique<Rectangle>(PointD{cx, cy}, w, h, name, color, width, style, rot);
    } else if (tag == "CIRCLE") {
        double cx, cy, rad;
        if (!(gs >> cx >> cy >> rad) || !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(rad)) {
            throw std::runtime_error("圆形参数不完整或无效");
        }
        shape = std::make_unique<Circle>(PointD{cx, cy}, rad, name, color, width, style);
    } else if (tag == "ELLIPSE") {
        double cx, cy, rx, ry;
        if (!(gs >> cx >> cy >> rx >> ry) || !std::isfinite(cx) || !std::isfinite(cy) ||
            !std::isfinite(rx) || !std::isfinite(ry)) {
            throw std::runtime_error("椭圆参数不完整或无效");
        }
        shape = std::make_unique<Ellipse>(PointD{cx, cy}, rx, ry, name, color, width, style, rot);
    } else {
        throw std::runtime_error("未知图形类型: " + tag);
    }

    shape->SetId(id);
    if (tag != "RECTANGLE" && tag != "ELLIPSE") shape->SetRecordedRotation(rot);
    return shape;
}

}  // namespace

int ShapeDocument::AddShape(std::unique_ptr<Shape> shape) {
    if (!shape) return 0;
    if (shape->GetId() <= 0) shape->SetId(nextId_);
    nextId_ = std::max(nextId_, shape->GetId() + 1);
    if (shape->GetName().empty()) {
        std::wostringstream ws;
        ws << ShapeTypeName(shape->GetType()) << L" " << shape->GetId();
        shape->SetName(ws.str());
    }
    const int id = shape->GetId();
    shapes_.push_back(std::move(shape));
    return id;
}

bool ShapeDocument::RemoveShape(int id) {
    auto it = std::find_if(shapes_.begin(), shapes_.end(), [id](const auto& s) { return s->GetId() == id; });
    if (it == shapes_.end()) return false;
    shapes_.erase(it);
    return true;
}

void ShapeDocument::Clear() {
    shapes_.clear();
    nextId_ = 1;
}

Shape* ShapeDocument::Find(int id) {
    for (auto& s : shapes_) if (s->GetId() == id) return s.get();
    return nullptr;
}

const Shape* ShapeDocument::Find(int id) const {
    for (const auto& s : shapes_) if (s->GetId() == id) return s.get();
    return nullptr;
}

Shape* ShapeDocument::HitTest(const PointD& p, double tolerance) const {
    for (auto it = shapes_.rbegin(); it != shapes_.rend(); ++it) {
        if ((*it)->HitTest(p, tolerance)) return it->get();
    }
    return nullptr;
}

std::string ShapeDocument::Serialize() const {
    std::ostringstream out;
    out << std::fixed << std::setprecision(4);
    out << "SHAPESTUDIO 1 " << nextId_ << "\n";
    for (const auto& ptr : shapes_) {
        const Shape& s = *ptr;
        const RgbColor c = s.GetColor();
        out << ShapeTypeTag(s.GetType()) << " | "
            << s.GetId() << " | "
            << SanitizeName(s.GetName()) << " | "
            << static_cast<int>(c.r) << ' ' << static_cast<int>(c.g) << ' ' << static_cast<int>(c.b) << " | "
            << s.GetLineWidth() << " | "
            << static_cast<int>(s.GetLineStyle()) << " | "
            << s.GetRotation() << " | ";

        switch (s.GetType()) {
            case ShapeType::Segment:
            case ShapeType::Polyline: {
                const auto& ls = static_cast<const LineShape&>(s);
                WritePoints(out, ls.GetPoints().data(), ls.GetPoints().size());
                break;
            }
            case ShapeType::Triangle: {
                const auto& t = static_cast<const Triangle&>(s);
                WritePoints(out, t.GetVertices().data(), 3);
                break;
            }
            case ShapeType::Polygon: {
                const auto& pg = static_cast<const Polygon&>(s);
                WritePoints(out, pg.GetVertices().data(), pg.GetVertices().size());
                break;
            }
            case ShapeType::Rectangle: {
                const auto& r = static_cast<const Rectangle&>(s);
                out << r.GetCenter().x << ' ' << r.GetCenter().y << ' ' << r.GetWidth() << ' ' << r.GetHeight();
                break;
            }
            case ShapeType::Circle: {
                const auto& ci = static_cast<const Circle&>(s);
                out << ci.GetCenter().x << ' ' << ci.GetCenter().y << ' ' << ci.GetRadius();
                break;
            }
            case ShapeType::Ellipse: {
                const auto& el = static_cast<const Ellipse&>(s);
                out << el.GetCenter().x << ' ' << el.GetCenter().y << ' ' << el.GetRadiusX() << ' ' << el.GetRadiusY();
                break;
            }
        }
        out << "\n";
    }
    return out.str();
}

bool ShapeDocument::Deserialize(const std::string& text, std::wstring& error) {
    try {
        std::istringstream in(text);
        std::string header;
        if (!std::getline(in, header)) throw std::runtime_error("文件内容为空");

        std::istringstream hs(header);
        std::string magic;
        int version = 0, savedNextId = 1;
        if (!(hs >> magic >> version >> savedNextId) || magic != "SHAPESTUDIO" || version != 1) {
            throw std::runtime_error("文件头无效，不是支持的 .shp 图形文件");
        }

        std::vector<std::unique_ptr<Shape>> loaded;
        int maxId = 0;
        std::string line;
        while (std::getline(in, line)) {
            line = Trim(line);
            if (line.empty()) continue;
            auto s = ParseShapeLine(line);
            maxId = std::max(maxId, s->GetId());
            loaded.push_back(std::move(s));
        }

        shapes_ = std::move(loaded);
        nextId_ = std::max(savedNextId, maxId + 1);
        error.clear();
        return true;
    } catch (const std::exception& ex) {
        error = Utf8ToWide(ex.what());
        return false;
    }
}

bool ShapeDocument::SaveToFile(const std::wstring& path, std::wstring& error) const {
    std::ofstream ofs(std::filesystem::path(path), std::ios::binary | std::ios::trunc);
    if (!ofs) {
        error = L"无法写入文件，请检查路径或写入权限。";
        return false;
    }
    const std::string data = Serialize();
    ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
    if (!ofs) {
        error = L"写入文件时发生错误。";
        return false;
    }
    return true;
}

bool ShapeDocument::LoadFromFile(const std::wstring& path, std::wstring& error) {
    std::ifstream ifs(std::filesystem::path(path), std::ios::binary);
    if (!ifs) {
        error = L"无法打开指定文件。";
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    if (!Deserialize(ss.str(), error)) return false;
    undoStack_.clear();
    return true;
}

void ShapeDocument::RecordUndo() {
    PushUndoSnapshot(Serialize());
}

void ShapeDocument::PushUndoSnapshot(std::string snapshot) {
    undoStack_.push_back(std::move(snapshot));
    if (undoStack_.size() > kMaxUndo) undoStack_.erase(undoStack_.begin());
}

bool ShapeDocument::Undo() {
    if (undoStack_.empty()) return false;
    std::string target = std::move(undoStack_.back());
    undoStack_.pop_back();
    std::wstring err;
    return Deserialize(target, err);
}

}  // namespace shapes
