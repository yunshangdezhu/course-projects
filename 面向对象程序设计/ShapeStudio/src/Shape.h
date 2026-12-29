#pragma once

#include "Geometry.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace shapes {

enum class LineStyle { Solid = 0, Dash = 1, Dot = 2, DashDot = 3 };
enum class ShapeType { Segment = 0, Polyline = 1, Triangle = 2, Rectangle = 3, Polygon = 4, Circle = 5, Ellipse = 6 };

const wchar_t* ShapeTypeName(ShapeType type);
const char* ShapeTypeTag(ShapeType type);

constexpr RgbColor kDefaultColor{27, 54, 93};
constexpr double kDefaultLineWidth = 2.5;

// 所有二维图形的公共抽象基类
class Shape {
public:
    Shape(std::wstring name, RgbColor color, double lineWidth, LineStyle style);
    virtual ~Shape() = default;
    Shape(const Shape&) = default;
    Shape& operator=(const Shape&) = delete;

    int GetId() const { return id_; }
    void SetId(int id) { id_ = id; }
    const std::wstring& GetName() const { return name_; }
    void SetName(const std::wstring& name) { name_ = name; }
    RgbColor GetColor() const { return color_; }
    void SetColor(RgbColor color) { color_ = color; }
    double GetLineWidth() const { return lineWidth_; }
    void SetLineWidth(double width);
    LineStyle GetLineStyle() const { return lineStyle_; }
    void SetLineStyle(LineStyle style) { lineStyle_ = style; }
    double GetRotation() const { return rotation_; }
    void SetRecordedRotation(double degrees) { rotation_ = NormalizeAngle(degrees); }

    // 公共模板方法：将外接包围盒左上角移动到指定坐标 (x, y)
    void MoveTo(double x, double y);

    virtual ShapeType GetType() const = 0;
    virtual std::unique_ptr<Shape> Clone() const = 0;
    virtual double Length() const = 0;
    virtual double Area() const = 0;
    virtual bool HasArea() const = 0;
    virtual size_t GetPointCount() const = 0;
    virtual RectD GetBounds() const = 0;
    virtual void Move(double dx, double dy) = 0;
    virtual void Rotate(double degrees) = 0;
    virtual bool HitTest(const PointD& p, double tolerance) const = 0;

protected:
    void AddRotation(double degrees) { rotation_ = NormalizeAngle(rotation_ + degrees); }

    int id_ = 0;
    std::wstring name_;
    RgbColor color_;
    double lineWidth_ = kDefaultLineWidth;
    LineStyle lineStyle_ = LineStyle::Solid;
    double rotation_ = 0.0;
};

// 线性图形抽象子类：直接维护顶点集合，统一实现长度、移动、旋转与命中判断
class LineShape : public Shape {
public:
    LineShape(std::vector<PointD> points, std::wstring name, RgbColor color, double lineWidth, LineStyle style);

    size_t GetPointCount() const override { return points_.size(); }
    const std::vector<PointD>& GetPoints() const { return points_; }
    double Length() const override;
    double Area() const override { return 0.0; }
    bool HasArea() const override { return false; }
    RectD GetBounds() const override;
    void Move(double dx, double dy) override;
    void Rotate(double degrees) override;
    bool HitTest(const PointD& p, double tolerance) const override;

protected:
    std::vector<PointD> points_;
};

// 区域型图形抽象子类：Length() 固定返回周长 Perimeter()，要求子类实现 Area()
class AreaShape : public Shape {
public:
    using Shape::Shape;
    double Length() const final { return Perimeter(); }
    bool HasArea() const override { return true; }
    virtual double Perimeter() const = 0;
};

// ---------------- 7 种具体图形类（各自维护静态实例计数） ----------------

class Segment final : public LineShape {
public:
    Segment(PointD a, PointD b, std::wstring name = L"", RgbColor color = kDefaultColor,
            double lineWidth = kDefaultLineWidth, LineStyle style = LineStyle::Solid);
    Segment(const Segment& other);
    ~Segment() override;

    static int InstanceCount() { return s_count; }
    ShapeType GetType() const override { return ShapeType::Segment; }
    std::unique_ptr<Shape> Clone() const override { return std::make_unique<Segment>(*this); }

private:
    static int s_count;
};

class Polyline final : public LineShape {
public:
    Polyline(std::vector<PointD> points, std::wstring name = L"", RgbColor color = kDefaultColor,
             double lineWidth = kDefaultLineWidth, LineStyle style = LineStyle::Solid);
    Polyline(const Polyline& other);
    ~Polyline() override;

    static int InstanceCount() { return s_count; }
    ShapeType GetType() const override { return ShapeType::Polyline; }
    std::unique_ptr<Shape> Clone() const override { return std::make_unique<Polyline>(*this); }

private:
    static int s_count;
};

class Triangle final : public AreaShape {
public:
    Triangle(std::array<PointD, 3> vertices, std::wstring name = L"", RgbColor color = kDefaultColor,
             double lineWidth = kDefaultLineWidth, LineStyle style = LineStyle::Solid);
    Triangle(const Triangle& other);
    ~Triangle() override;

    static int InstanceCount() { return s_count; }
    ShapeType GetType() const override { return ShapeType::Triangle; }
    std::unique_ptr<Shape> Clone() const override { return std::make_unique<Triangle>(*this); }
    const std::array<PointD, 3>& GetVertices() const { return vertices_; }
    size_t GetPointCount() const override { return 3; }
    double Perimeter() const override;
    double Area() const override;
    RectD GetBounds() const override;
    void Move(double dx, double dy) override;
    void Rotate(double degrees) override;
    bool HitTest(const PointD& p, double tolerance) const override;

private:
    std::array<PointD, 3> vertices_;
    static int s_count;
};

class Rectangle final : public AreaShape {
public:
    Rectangle(PointD center, double width, double height, std::wstring name = L"",
              RgbColor color = kDefaultColor, double lineWidth = kDefaultLineWidth,
              LineStyle style = LineStyle::Solid, double rotationDeg = 0.0);
    Rectangle(const Rectangle& other);
    ~Rectangle() override;

    static int InstanceCount() { return s_count; }
    ShapeType GetType() const override { return ShapeType::Rectangle; }
    std::unique_ptr<Shape> Clone() const override { return std::make_unique<Rectangle>(*this); }
    PointD GetCenter() const { return center_; }
    double GetWidth() const { return width_; }
    double GetHeight() const { return height_; }
    std::array<PointD, 4> GetCorners() const;
    size_t GetPointCount() const override { return 4; }
    double Perimeter() const override { return 2.0 * (width_ + height_); }
    double Area() const override { return width_ * height_; }
    RectD GetBounds() const override;
    void Move(double dx, double dy) override;
    void Rotate(double degrees) override { AddRotation(degrees); }
    bool HitTest(const PointD& p, double tolerance) const override;

private:
    PointD center_;
    double width_;
    double height_;
    static int s_count;
};

class Polygon final : public AreaShape {
public:
    Polygon(std::vector<PointD> vertices, std::wstring name = L"", RgbColor color = kDefaultColor,
            double lineWidth = kDefaultLineWidth, LineStyle style = LineStyle::Solid);
    Polygon(const Polygon& other);
    ~Polygon() override;

    static int InstanceCount() { return s_count; }
    ShapeType GetType() const override { return ShapeType::Polygon; }
    std::unique_ptr<Shape> Clone() const override { return std::make_unique<Polygon>(*this); }
    const std::vector<PointD>& GetVertices() const { return vertices_; }
    size_t GetPointCount() const override { return vertices_.size(); }
    double Perimeter() const override;
    double Area() const override;
    RectD GetBounds() const override;
    void Move(double dx, double dy) override;
    void Rotate(double degrees) override;
    bool HitTest(const PointD& p, double tolerance) const override;

private:
    std::vector<PointD> vertices_;
    static int s_count;
};

class Circle final : public AreaShape {
public:
    Circle(PointD center, double radius, std::wstring name = L"", RgbColor color = kDefaultColor,
           double lineWidth = kDefaultLineWidth, LineStyle style = LineStyle::Solid);
    Circle(const Circle& other);
    ~Circle() override;

    static int InstanceCount() { return s_count; }
    ShapeType GetType() const override { return ShapeType::Circle; }
    std::unique_ptr<Shape> Clone() const override { return std::make_unique<Circle>(*this); }
    PointD GetCenter() const { return center_; }
    double GetRadius() const { return radius_; }
    size_t GetPointCount() const override { return 1; }
    double Perimeter() const override { return 2.0 * kPi * radius_; }
    double Area() const override { return kPi * radius_ * radius_; }
    RectD GetBounds() const override;
    void Move(double dx, double dy) override;
    void Rotate(double degrees) override { AddRotation(degrees); }
    bool HitTest(const PointD& p, double tolerance) const override;

private:
    PointD center_;
    double radius_;
    static int s_count;
};

class Ellipse final : public AreaShape {
public:
    Ellipse(PointD center, double rx, double ry, std::wstring name = L"",
            RgbColor color = kDefaultColor, double lineWidth = kDefaultLineWidth,
            LineStyle style = LineStyle::Solid, double rotationDeg = 0.0);
    Ellipse(const Ellipse& other);
    ~Ellipse() override;

    static int InstanceCount() { return s_count; }
    ShapeType GetType() const override { return ShapeType::Ellipse; }
    std::unique_ptr<Shape> Clone() const override { return std::make_unique<Ellipse>(*this); }
    PointD GetCenter() const { return center_; }
    double GetRadiusX() const { return rx_; }
    double GetRadiusY() const { return ry_; }
    size_t GetPointCount() const override { return 1; }
    double Perimeter() const override;
    double Area() const override { return kPi * rx_ * ry_; }
    RectD GetBounds() const override;
    void Move(double dx, double dy) override;
    void Rotate(double degrees) override { AddRotation(degrees); }
    bool HitTest(const PointD& p, double tolerance) const override;

private:
    PointD center_;
    double rx_;
    double ry_;
    static int s_count;
};

}  // namespace shapes
