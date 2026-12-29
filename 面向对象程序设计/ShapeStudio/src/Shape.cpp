#include "Shape.h"

#include <stdexcept>

namespace shapes {

namespace {

bool HitPolygon(const PointD& p, const PointD* pts, size_t n, double tol) {
    if (PointInPolygon(p, pts, n)) return true;
    const double pick = std::max(0.0, tol) + 1e-6;
    for (size_t i = 0; i < n; ++i) {
        if (DistanceToSegment(p, pts[i], pts[(i + 1) % n]) <= pick) return true;
    }
    return false;
}

double CalcPolygonPerimeter(const PointD* pts, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += Distance(pts[i], pts[(i + 1) % n]);
    return sum;
}

// 鞋带公式（Shoelace）计算任意简单多边形面积
double CalcPolygonArea(const PointD* pts, size_t n) {
    double twice = 0.0;
    for (size_t i = 0; i < n; ++i) twice += Cross(pts[i], pts[(i + 1) % n]);
    return std::fabs(twice) * 0.5;
}

}  // namespace

const wchar_t* ShapeTypeName(ShapeType type) {
    switch (type) {
        case ShapeType::Segment:   return L"线段";
        case ShapeType::Polyline:  return L"折线";
        case ShapeType::Triangle:  return L"三角形";
        case ShapeType::Rectangle: return L"矩形";
        case ShapeType::Polygon:   return L"多边形";
        case ShapeType::Circle:    return L"圆";
        case ShapeType::Ellipse:   return L"椭圆";
    }
    return L"图形";
}

const char* ShapeTypeTag(ShapeType type) {
    static const char* kTags[] = {"SEGMENT", "POLYLINE", "TRIANGLE", "RECTANGLE", "POLYGON", "CIRCLE", "ELLIPSE"};
    return kTags[static_cast<int>(type)];
}

// ---------------- Shape ----------------
Shape::Shape(std::wstring name, RgbColor color, double lineWidth, LineStyle style)
    : name_(std::move(name)), color_(color), lineStyle_(style) {
    SetLineWidth(lineWidth);
}

void Shape::SetLineWidth(double width) {
    if (!(width > 0.0) || width > 32.0) {
        throw std::invalid_argument("线宽必须在 (0, 32] 范围内");
    }
    lineWidth_ = width;
}

void Shape::MoveTo(double x, double y) {
    const RectD b = GetBounds();
    Move(x - b.x, y - b.y);
}

// ---------------- LineShape ----------------
LineShape::LineShape(std::vector<PointD> points, std::wstring name, RgbColor color, double lineWidth, LineStyle style)
    : Shape(std::move(name), color, lineWidth, style), points_(std::move(points)) {}

double LineShape::Length() const {
    double total = 0.0;
    for (size_t i = 1; i < points_.size(); ++i) total += Distance(points_[i - 1], points_[i]);
    return total;
}

RectD LineShape::GetBounds() const {
    return CalcBounds(points_.data(), points_.size());
}

void LineShape::Move(double dx, double dy) {
    for (PointD& p : points_) { p.x += dx; p.y += dy; }
}

void LineShape::Rotate(double degrees) {
    const PointD pivot = CalcAverage(points_.data(), points_.size());
    for (PointD& p : points_) p = RotatePoint(p, pivot, degrees);
    AddRotation(degrees);
}

bool LineShape::HitTest(const PointD& p, double tolerance) const {
    const double pick = std::max(0.0, tolerance);
    for (size_t i = 1; i < points_.size(); ++i) {
        if (DistanceToSegment(p, points_[i - 1], points_[i]) <= pick) return true;
    }
    return false;
}

// ---------------- Segment ----------------
int Segment::s_count = 0;

Segment::Segment(PointD a, PointD b, std::wstring name, RgbColor color, double lineWidth, LineStyle style)
    : LineShape({a, b}, std::move(name), color, lineWidth, style) {
    if (Distance(a, b) < 1e-6) throw std::invalid_argument("线段两个端点不能重合");
    ++s_count;
}
Segment::Segment(const Segment& other) : LineShape(other) { ++s_count; }
Segment::~Segment() { --s_count; }

// ---------------- Polyline ----------------
int Polyline::s_count = 0;

Polyline::Polyline(std::vector<PointD> points, std::wstring name, RgbColor color, double lineWidth, LineStyle style)
    : LineShape(std::move(points), std::move(name), color, lineWidth, style) {
    if (points_.size() < 2) throw std::invalid_argument("折线至少需要 2 个顶点");
    if (Length() < 1e-6) throw std::invalid_argument("折线长度不能为 0");
    ++s_count;
}
Polyline::Polyline(const Polyline& other) : LineShape(other) { ++s_count; }
Polyline::~Polyline() { --s_count; }

// ---------------- Triangle ----------------
int Triangle::s_count = 0;

Triangle::Triangle(std::array<PointD, 3> vertices, std::wstring name, RgbColor color, double lineWidth, LineStyle style)
    : AreaShape(std::move(name), color, lineWidth, style), vertices_(vertices) {
    if (Area() < 1e-6) throw std::invalid_argument("三角形三个顶点不能共线");
    ++s_count;
}
Triangle::Triangle(const Triangle& other) : AreaShape(other), vertices_(other.vertices_) { ++s_count; }
Triangle::~Triangle() { --s_count; }

double Triangle::Perimeter() const { return CalcPolygonPerimeter(vertices_.data(), 3); }
double Triangle::Area() const { return CalcPolygonArea(vertices_.data(), 3); }
RectD Triangle::GetBounds() const { return CalcBounds(vertices_.data(), 3); }
void Triangle::Move(double dx, double dy) { for (PointD& p : vertices_) { p.x += dx; p.y += dy; } }
void Triangle::Rotate(double degrees) {
    const PointD pivot = CalcAverage(vertices_.data(), 3);
    for (PointD& p : vertices_) p = RotatePoint(p, pivot, degrees);
    AddRotation(degrees);
}
bool Triangle::HitTest(const PointD& p, double tolerance) const {
    return HitPolygon(p, vertices_.data(), 3, tolerance);
}

// ---------------- Rectangle ----------------
int Rectangle::s_count = 0;

Rectangle::Rectangle(PointD center, double width, double height, std::wstring name,
                     RgbColor color, double lineWidth, LineStyle style, double rotationDeg)
    : AreaShape(std::move(name), color, lineWidth, style), center_(center), width_(width), height_(height) {
    if (!(width > 1e-6) || !(height > 1e-6)) throw std::invalid_argument("矩形宽和高必须大于 0");
    rotation_ = NormalizeAngle(rotationDeg);
    ++s_count;
}
Rectangle::Rectangle(const Rectangle& other)
    : AreaShape(other), center_(other.center_), width_(other.width_), height_(other.height_) { ++s_count; }
Rectangle::~Rectangle() { --s_count; }

std::array<PointD, 4> Rectangle::GetCorners() const {
    const double hw = width_ * 0.5, hh = height_ * 0.5;
    std::array<PointD, 4> corners = {{
        {center_.x - hw, center_.y - hh}, {center_.x + hw, center_.y - hh},
        {center_.x + hw, center_.y + hh}, {center_.x - hw, center_.y + hh}
    }};
    for (PointD& pt : corners) pt = RotatePoint(pt, center_, rotation_);
    return corners;
}

RectD Rectangle::GetBounds() const {
    const auto c = GetCorners();
    return CalcBounds(c.data(), 4);
}
void Rectangle::Move(double dx, double dy) { center_.x += dx; center_.y += dy; }

bool Rectangle::HitTest(const PointD& p, double tolerance) const {
    const PointD local = RotatePoint(p, center_, -rotation_) - center_;
    const double pad = std::max(0.0, tolerance);
    return std::fabs(local.x) <= width_ * 0.5 + pad && std::fabs(local.y) <= height_ * 0.5 + pad;
}

// ---------------- Polygon ----------------
int Polygon::s_count = 0;

Polygon::Polygon(std::vector<PointD> vertices, std::wstring name, RgbColor color, double lineWidth, LineStyle style)
    : AreaShape(std::move(name), color, lineWidth, style), vertices_(std::move(vertices)) {
    if (vertices_.size() < 3) throw std::invalid_argument("多边形至少需要 3 个顶点");
    if (Area() < 1e-6) throw std::invalid_argument("多边形面积不能为 0");
    ++s_count;
}
Polygon::Polygon(const Polygon& other) : AreaShape(other), vertices_(other.vertices_) { ++s_count; }
Polygon::~Polygon() { --s_count; }

double Polygon::Perimeter() const { return CalcPolygonPerimeter(vertices_.data(), vertices_.size()); }
double Polygon::Area() const { return CalcPolygonArea(vertices_.data(), vertices_.size()); }
RectD Polygon::GetBounds() const { return CalcBounds(vertices_.data(), vertices_.size()); }
void Polygon::Move(double dx, double dy) { for (PointD& p : vertices_) { p.x += dx; p.y += dy; } }
void Polygon::Rotate(double degrees) {
    const PointD pivot = CalcAverage(vertices_.data(), vertices_.size());
    for (PointD& p : vertices_) p = RotatePoint(p, pivot, degrees);
    AddRotation(degrees);
}
bool Polygon::HitTest(const PointD& p, double tolerance) const {
    return HitPolygon(p, vertices_.data(), vertices_.size(), tolerance);
}

// ---------------- Circle ----------------
int Circle::s_count = 0;

Circle::Circle(PointD center, double radius, std::wstring name, RgbColor color, double lineWidth, LineStyle style)
    : AreaShape(std::move(name), color, lineWidth, style), center_(center), radius_(radius) {
    if (!(radius > 1e-6)) throw std::invalid_argument("圆半径必须大于 0");
    ++s_count;
}
Circle::Circle(const Circle& other) : AreaShape(other), center_(other.center_), radius_(other.radius_) { ++s_count; }
Circle::~Circle() { --s_count; }

RectD Circle::GetBounds() const { return {center_.x - radius_, center_.y - radius_, radius_ * 2.0, radius_ * 2.0}; }
void Circle::Move(double dx, double dy) { center_.x += dx; center_.y += dy; }
bool Circle::HitTest(const PointD& p, double tolerance) const {
    return Distance(p, center_) <= radius_ + std::max(0.0, tolerance);
}

// ---------------- Ellipse ----------------
int Ellipse::s_count = 0;

Ellipse::Ellipse(PointD center, double rx, double ry, std::wstring name,
                 RgbColor color, double lineWidth, LineStyle style, double rotationDeg)
    : AreaShape(std::move(name), color, lineWidth, style), center_(center), rx_(rx), ry_(ry) {
    if (!(rx > 1e-6) || !(ry > 1e-6)) throw std::invalid_argument("椭圆半轴必须大于 0");
    rotation_ = NormalizeAngle(rotationDeg);
    ++s_count;
}
Ellipse::Ellipse(const Ellipse& other)
    : AreaShape(other), center_(other.center_), rx_(other.rx_), ry_(other.ry_) { ++s_count; }
Ellipse::~Ellipse() { --s_count; }

double Ellipse::Perimeter() const {
    // 拉马努金第二近似公式
    const double h = ((rx_ - ry_) * (rx_ - ry_)) / ((rx_ + ry_) * (rx_ + ry_));
    return kPi * (rx_ + ry_) * (1.0 + 3.0 * h / (10.0 + std::sqrt(4.0 - 3.0 * h)));
}

RectD Ellipse::GetBounds() const {
    const double rad = rotation_ * kPi / 180.0;
    const double c = std::cos(rad), s = std::sin(rad);
    const double ex = std::sqrt(rx_ * rx_ * c * c + ry_ * ry_ * s * s);
    const double ey = std::sqrt(rx_ * rx_ * s * s + ry_ * ry_ * c * c);
    return {center_.x - ex, center_.y - ey, ex * 2.0, ey * 2.0};
}

void Ellipse::Move(double dx, double dy) { center_.x += dx; center_.y += dy; }

bool Ellipse::HitTest(const PointD& p, double tolerance) const {
    const PointD local = RotatePoint(p, center_, -rotation_) - center_;
    const double pad = std::max(0.0, tolerance);
    const double ax = rx_ + pad, ay = ry_ + pad;
    return (local.x * local.x) / (ax * ax) + (local.y * local.y) / (ay * ay) <= 1.0;
}

}  // namespace shapes
