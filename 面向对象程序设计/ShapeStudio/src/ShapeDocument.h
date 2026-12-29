#pragma once

#include "Shape.h"

#include <memory>
#include <string>
#include <vector>

namespace shapes {

// 图形文档类：负责多态图形管理、纯文本(.shp)读写与轻量级撤销
class ShapeDocument {
public:
    int AddShape(std::unique_ptr<Shape> shape);
    bool RemoveShape(int id);
    void Clear();
    Shape* Find(int id);
    const Shape* Find(int id) const;
    Shape* HitTest(const PointD& p, double tolerance) const;

    const std::vector<std::unique_ptr<Shape>>& GetShapes() const { return shapes_; }
    size_t Count() const { return shapes_.size(); }

    // 纯文本序列化与文件存取
    std::string Serialize() const;
    bool Deserialize(const std::string& text, std::wstring& error);
    bool SaveToFile(const std::wstring& path, std::wstring& error) const;
    bool LoadFromFile(const std::wstring& path, std::wstring& error);

    // 轻量级文本快照撤销（上限 50 步）
    void RecordUndo();
    void PushUndoSnapshot(std::string snapshot);
    bool Undo();
    bool CanUndo() const { return !undoStack_.empty(); }
    void ClearUndo() { undoStack_.clear(); }

private:
    std::vector<std::unique_ptr<Shape>> shapes_;
    int nextId_ = 1;
    std::vector<std::string> undoStack_;
    static constexpr size_t kMaxUndo = 50;
};

}  // namespace shapes
