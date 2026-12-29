#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace shapes {

constexpr double kPi = 3.14159265358979323846;

struct PointD {
    double x = 0.0;
    double y = 0.0;

    PointD operator+(const PointD& o) const { return {x + o.x, y + o.y}; }
    PointD operator-(const PointD& o) const { return {x - o.x, y - o.y}; }
    PointD operator*(double k) const { return {x * k, y * k}; }
    PointD& operator+=(const PointD& o) { x += o.x; y += o.y; return *this; }
};

struct RectD {
    double x = 0.0;
    double y = 0.0;
    double width = 0.0;
    double height = 0.0;
};

struct RgbColor {
    unsigned char r = 27;
    unsigned char g = 54;
    unsigned char b = 93;
    bool operator==(const RgbColor& o) const { return r == o.r && g == o.g && b == o.b; }
    bool operator!=(const RgbColor& o) const { return !(*this == o); }
};

inline double Dot(const PointD& a, const PointD& b) { return a.x * b.x + a.y * b.y; }
inline double Cross(const PointD& a, const PointD& b) { return a.x * b.y - a.y * b.x; }

inline double Distance(const PointD& a, const PointD& b) {
    const double dx = a.x - b.x;
    const double dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

inline double NormalizeAngle(double degrees) {
    double v = std::fmod(degrees, 360.0);
    if (v < 0.0) v += 360.0;
    if (v >= 360.0 - 1e-9) v = 0.0;
    return v;
}

// 绕指定中心点旋转（角度制，顺时针对应屏幕坐标系）
inline PointD RotatePoint(const PointD& p, const PointD& origin, double degrees) {
    const double rad = degrees * kPi / 180.0;
    const double c = std::cos(rad), s = std::sin(rad);
    const double dx = p.x - origin.x, dy = p.y - origin.y;
    return {origin.x + dx * c - dy * s, origin.y + dx * s + dy * c};
}

// 点到线段的最短距离
inline double DistanceToSegment(const PointD& p, const PointD& a, const PointD& b) {
    const PointD ab = b - a;
    const double len2 = Dot(ab, ab);
    if (len2 < 1e-12) return Distance(p, a);
    double t = std::max(0.0, std::min(1.0, Dot(p - a, ab) / len2));
    return Distance(p, a + ab * t);
}

// 射线法判断点是否在多边形内部
inline bool PointInPolygon(const PointD& p, const PointD* pts, size_t n) {
    bool inside = false;
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const PointD& a = pts[i];
        const PointD& b = pts[j];
        if (((a.y > p.y) != (b.y > p.y)) &&
            (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x)) {
            inside = !inside;
        }
    }
    return inside;
}

inline RectD CalcBounds(const PointD* pts, size_t n) {
    double minX = pts[0].x, maxX = pts[0].x;
    double minY = pts[0].y, maxY = pts[0].y;
    for (size_t i = 1; i < n; ++i) {
        minX = std::min(minX, pts[i].x); maxX = std::max(maxX, pts[i].x);
        minY = std::min(minY, pts[i].y); maxY = std::max(maxY, pts[i].y);
    }
    return {minX, minY, maxX - minX, maxY - minY};
}

inline PointD CalcAverage(const PointD* pts, size_t n) {
    PointD sum;
    for (size_t i = 0; i < n; ++i) sum += pts[i];
    return sum * (1.0 / static_cast<double>(n));
}

}  // namespace shapes
