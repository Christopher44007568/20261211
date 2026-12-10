#pragma once

// text_rope::Rope
//
// A persistent, immutable, reference-counted text rope over char code units.
// The public sequence is always identical to the corresponding std::string.
// Structural operations share leaf text and unchanged subtrees; they never
// mutate a node reachable from an existing Rope.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <malloc.h>
#endif

namespace rope {

using Size = std::size_t;
inline constexpr Size npos = static_cast<Size>(-1);

class Node;
#if defined(__GNUC__) || defined(__clang__)
#define ROPE_NOINLINE __attribute__((noinline))
#else
#define ROPE_NOINLINE
#endif

void destroy_node(Node* node) noexcept;

// Intrusive owning pointer for immutable rope nodes. The node's atomic
// reference count makes copies safe for concurrent read-only users.
class NodePtr {
public:
    NodePtr() noexcept = default;

    // Adopts an object whose initial reference count is one.
    explicit NodePtr(Node* node) noexcept : node_(node) {}

    NodePtr(const NodePtr& other) noexcept : node_(other.node_) {
        retain(node_);
    }

    NodePtr(NodePtr&& other) noexcept : node_(other.node_) {
        other.node_ = nullptr;
    }

    ~NodePtr() {
        reset();
    }

    NodePtr& operator=(const NodePtr& other) noexcept {
        if (this == &other) {
            return *this;
        }
        reset();
        node_ = other.node_;
        retain(node_);
        return *this;
    }

    NodePtr& operator=(NodePtr&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        reset();
        node_ = other.node_;
        other.node_ = nullptr;
        return *this;
    }

    Node* get() const noexcept {
        return node_;
    }

    Node& operator*() const noexcept {
        return *node_;
    }

    Node* operator->() const noexcept {
        return node_;
    }

    explicit operator bool() const noexcept {
        return node_ != nullptr;
    }

    bool operator==(std::nullptr_t) const noexcept {
        return node_ == nullptr;
    }

    bool operator!=(std::nullptr_t) const noexcept {
        return node_ != nullptr;
    }

    Node* release() noexcept {
        Node* result = node_;
        node_ = nullptr;
        return result;
    }

    void reset(Node* node = nullptr) noexcept;

private:
    static void retain(Node* node) noexcept;
    Node* node_ = nullptr;
};

class Node {
public:
    std::atomic<int> reference_count{1};
    int height = 0;
    Size length = 0;

    // Node is a compact non-polymorphic base. destroy_node() dispatches to
    // the concrete final type so a deleted pointer never crosses a virtual
    // destructor boundary.
    ~Node() = default;

    void retain() noexcept {
        reference_count.fetch_add(1, std::memory_order_relaxed);
    }

    void release() noexcept {
        if (reference_count.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            destroy_node(this);
        }
    }
};

inline bool is_leaf_node(const Node& node) noexcept {
    // Leaf nodes always have height one. Every internal node has two leaf or
    // internal children and therefore height at least two.
    return node.height == 1;
}

inline void NodePtr::reset(Node* node) noexcept {
    if (node_ != nullptr) {
        node_->release();
    }
    node_ = node;
}

inline void NodePtr::retain(Node* node) noexcept {
    if (node != nullptr) {
        node->retain();
    }
}

class LeafNode final : public Node {
public:
    static LeafNode* create(const char* data, Size text_length) {
        const Size allocation_size = sizeof(LeafNode) + text_length;
        void* storage = ::operator new(allocation_size);
        LeafNode* leaf = new (storage) LeafNode(text_length);
        std::memcpy(leaf->character_data, data, text_length);
        return leaf;
    }

    std::string_view text() const noexcept {
        return {character_data, text_length_};
    }

private:
    explicit LeafNode(Size text_length) : text_length_(text_length) {
        length = text_length_;
        height = 1;
    }

    Size text_length_;
    char character_data[1];
};

class InternalNode final : public Node {
public:
    InternalNode(NodePtr left, NodePtr right)
        : left_(std::move(left)), right_(std::move(right)) {
        length = left_->length + right_->length;
        height = 1 + std::max(left_->height, right_->height);
    }

    const NodePtr& left() const noexcept {
        return left_;
    }

    const NodePtr& right() const noexcept {
        return right_;
    }

private:
    NodePtr left_;
    NodePtr right_;
};

 ROPE_NOINLINE inline void destroy_node(Node* node) noexcept {
    if (is_leaf_node(*node)) {
        delete static_cast<LeafNode*>(node);
    } else {
        delete static_cast<InternalNode*>(node);
    }
}

inline Size node_length(const Node* node) noexcept {
    return node == nullptr ? 0 : node->length;
}

inline int node_height(const Node* node) noexcept {
    return node == nullptr ? 0 : node->height;
}

inline NodePtr make_leaf(std::string_view text) {
    if (text.empty()) {
        return {};
    }
    return NodePtr(LeafNode::create(text.data(), text.size()));
}

inline NodePtr make_internal(const NodePtr& left, const NodePtr& right) {
    if (left == nullptr || right == nullptr) {
        throw std::logic_error("rope internal node requires two children");
    }
    if (left->length > npos - right->length) {
        throw std::length_error("rope length overflow");
    }
    return NodePtr(new InternalNode(NodePtr(left), NodePtr(right)));
}

// AVL rotations. The input node is a newly created temporary owner in join(),
// but these functions only read it and create fresh immutable nodes.
inline NodePtr balance_avl(NodePtr node) {
    const Node* current = node.get();
    const InternalNode& internal = static_cast<const InternalNode&>(*current);
    const NodePtr& left = internal.left();
    const NodePtr& right = internal.right();

    const int left_height = node_height(left.get());
    const int right_height = node_height(right.get());

    if (left_height > right_height + 1) {
        const InternalNode& left_internal =
            static_cast<const InternalNode&>(*left);
        const NodePtr& left_left = left_internal.left();
        const NodePtr& left_right = left_internal.right();

        if (node_height(left_left.get()) >= node_height(left_right.get())) {
            NodePtr new_right = make_internal(left_right, right);
            return make_internal(left_left, new_right);
        }

        const InternalNode& middle_internal =
            static_cast<const InternalNode&>(*left_right);
        const NodePtr& middle_left = middle_internal.left();
        const NodePtr& middle_right = middle_internal.right();

        NodePtr new_left = make_internal(left_left, middle_left);
        NodePtr new_right = make_internal(middle_right, right);
        return make_internal(new_left, new_right);
    }

    if (right_height > left_height + 1) {
        const InternalNode& right_internal =
            static_cast<const InternalNode&>(*right);
        const NodePtr& right_left = right_internal.left();
        const NodePtr& right_right = right_internal.right();

        if (node_height(right_right.get()) >=
            node_height(right_left.get())) {
            NodePtr new_left = make_internal(left, right_left);
            return make_internal(new_left, right_right);
        }

        const InternalNode& middle_internal =
            static_cast<const InternalNode&>(*right_left);
        const NodePtr& middle_left = middle_internal.left();
        const NodePtr& middle_right = middle_internal.right();

        NodePtr new_left = make_internal(left, middle_left);
        NodePtr new_right = make_internal(middle_right, right_right);
        return make_internal(new_left, new_right);
    }

    return node;
}

// Concatenates two balanced ropes while preserving AVL height. Complexity is
// O(height difference), which is logarithmic in the represented sequence.
inline NodePtr join_nodes(const NodePtr& left, const NodePtr& right) {
    if (!left) {
        return right;
    }
    if (!right) {
        return left;
    }

    const int left_height = node_height(left.get());
    const int right_height = node_height(right.get());

    if (left_height > right_height + 1) {
        const InternalNode& left_internal =
            static_cast<const InternalNode&>(*left);
        NodePtr joined_right =
            join_nodes(left_internal.right(), right);
        NodePtr rebuilt =
            make_internal(left_internal.left(), joined_right);
        return balance_avl(std::move(rebuilt));
    }

    if (right_height > left_height + 1) {
        const InternalNode& right_internal =
            static_cast<const InternalNode&>(*right);
        NodePtr joined_left =
            join_nodes(left, right_internal.left());
        NodePtr rebuilt =
            make_internal(joined_left, right_internal.right());
        return balance_avl(std::move(rebuilt));
    }

    return make_internal(left, right);
}

using SplitPair = std::pair<NodePtr, NodePtr>;

// Splits node into the first offset characters and the remaining characters.
// Both returned trees are AVL-balanced and share untouched subtrees.
inline SplitPair split_nodes(const NodePtr& node, Size offset) {
    if (offset == 0) {
        return {NodePtr(), node};
    }
    if (offset == node->length) {
        return {node, NodePtr()};
    }

    if (is_leaf_node(*node)) {
        const std::string_view text =
            static_cast<const LeafNode&>(*node).text();
        NodePtr prefix = make_leaf(text.substr(0, offset));
        NodePtr suffix = make_leaf(text.substr(offset));
        return {std::move(prefix), std::move(suffix)};
    }

    const InternalNode& internal =
        static_cast<const InternalNode&>(*node);
    const NodePtr& left = internal.left();
    const NodePtr& right = internal.right();
    const Size left_length = left->length;

    if (offset < left_length) {
        SplitPair left_parts = split_nodes(left, offset);
        NodePtr suffix = join_nodes(left_parts.second, right);
        return {std::move(left_parts.first), std::move(suffix)};
    }

    if (offset == left_length) {
        return {left, right};
    }

    SplitPair right_parts = split_nodes(right, offset - left_length);
    NodePtr prefix = join_nodes(left, right_parts.first);
    return {std::move(prefix), std::move(right_parts.second)};
}

struct MemoryInfo {
    Size logical_bytes = 0;
    Size unique_nodes = 0;
    Size unique_leaf_nodes = 0;
    Size unique_internal_nodes = 0;
    Size reachable_node_references = 0;
    Size leaf_references = 0;
    Size node_allocation_bytes = 0;
    Size text_length_bytes = 0;
    Size text_capacity_bytes = 0;
    Size text_allocation_bytes = 0;

    Size allocated_bytes() const noexcept {
        return node_allocation_bytes + text_allocation_bytes;
    }
};

#if defined(__linux__)
inline Size usable_allocation_size(const void* pointer) noexcept {
    if (pointer == nullptr) {
        return 0;
    }
    return static_cast<Size>(
        malloc_usable_size(const_cast<void*>(pointer)));
}
#else
inline Size usable_allocation_size(const void*) noexcept {
    return 0;
}
#endif

inline void append_range(const Node* node, Size offset, Size length,
                         std::string& output) {
    if (node == nullptr || length == 0) {
        return;
    }

    if (is_leaf_node(*node)) {
        const std::string_view text =
            static_cast<const LeafNode&>(*node).text();
        const Size available = text.size() - std::min(offset, text.size());
        const Size take = std::min(length, available);
        const Size start = std::min(offset, text.size());
        output.append(text.data() + start, take);
        return;
    }

    const InternalNode& internal =
        static_cast<const InternalNode&>(*node);
    const Node* left = internal.left().get();
    const Node* right = internal.right().get();
    const Size left_length = node_length(left);

    if (offset < left_length) {
        const Size left_take = std::min(length, left_length - offset);
        append_range(left, offset, left_take, output);
        if (length > left_take) {
            append_range(right, 0, length - left_take, output);
        }
        return;
    }

    append_range(right, offset - left_length, length, output);
}

class Reader;

class Rope {
public:
    Rope() noexcept = default;

    explicit Rope(std::string text)
        : root_(make_leaf(std::move(text))) {}

    explicit Rope(std::string_view text)
        : root_(make_leaf(std::string(text))) {}

    Rope(const char* text)
        : root_(make_leaf(text == nullptr ? std::string{}
                                         : std::string(text))) {}

    static Rope from_owned(std::string text) noexcept {
        Rope result;
        result.root_ = make_leaf(std::move(text));
        return result;
    }

    Rope(const Rope&) = default;
    Rope(Rope&&) noexcept = default;
    Rope& operator=(const Rope&) = default;
    Rope& operator=(Rope&&) noexcept = default;
    ~Rope() = default;

    Size size() const noexcept {
        return root_ == nullptr ? 0 : root_->length;
    }

    bool empty() const noexcept {
        return size() == 0;
    }

    char at(Size index) const {
        if (index >= size()) {
            throw std::out_of_range("rope index is out of range");
        }
        return at_unchecked(index);
    }

    char operator[](Size index) const noexcept {
        return at_unchecked(index);
    }

    Rope slice(Size offset, Size length = npos) const {
        const Size total = size();
        if (offset > total) {
            throw std::out_of_range("rope slice offset is out of range");
        }

        const Size available = total - offset;
        const Size wanted = length == npos ? available
                                           : std::min(length, available);
        if (wanted == 0 || root_ == nullptr) {
            return Rope{};
        }

        SplitPair before_and_rest = split_nodes(root_, offset);
        SplitPair part_and_after =
            split_nodes(before_and_rest.second, wanted);
        return Rope(std::move(part_and_after.first));
    }

    Rope substr(Size offset, Size count = npos) const {
        return slice(offset, count);
    }

    std::string to_string() const {
        std::string result;
        result.reserve(size());
        append_range(root_.get(), 0, size(), result);
        return result;
    }

    void append_to(std::string& output) const {
        append_range(root_.get(), 0, size(), output);
    }

    Reader reader() const;

    MemoryInfo memory_info() const {
        MemoryInfo info;
        info.logical_bytes = size();
        if (root_ == nullptr) {
            return info;
        }

        std::unordered_set<const Node*> unique_nodes;
        std::vector<const Node*> stack;
        stack.push_back(root_.get());

        while (!stack.empty()) {
            const Node* node = stack.back();
            stack.pop_back();

            ++info.reachable_node_references;
            info.node_allocation_bytes += usable_allocation_size(node);

            if (is_leaf_node(*node)) {
                ++info.leaf_references;
                const LeafNode& leaf =
                    static_cast<const LeafNode&>(*node);
                const std::string_view text = leaf.text();
                info.text_length_bytes += text.size();
                info.text_capacity_bytes += text.size();
                // Leaf metadata and character storage are one allocation and
                // are already included in node_allocation_bytes.
                info.text_allocation_bytes = 0;

                if (unique_nodes.insert(node).second) {
                    ++info.unique_nodes;
                    ++info.unique_leaf_nodes;
                }
                continue;
            }

            if (unique_nodes.insert(node).second) {
                ++info.unique_nodes;
                ++info.unique_internal_nodes;
            }

            const InternalNode& internal =
                static_cast<const InternalNode&>(*node);
            if (internal.left()) {
                stack.push_back(internal.left().get());
            }
            if (internal.right()) {
                stack.push_back(internal.right().get());
            }
        }

        return info;
    }

    // Exposed for white-box identity and invariant tests.
    const Node* debug_root() const noexcept {
        return root_.get();
    }

private:
    friend Reader;
    friend Rope concat_rope(const Rope& left, const Rope& right);

    explicit Rope(NodePtr root) : root_(std::move(root)) {}

    char at_unchecked(Size index) const noexcept {
        const Node* node = root_.get();
        while (!is_leaf_node(*node)) {
            const InternalNode& internal =
                static_cast<const InternalNode&>(*node);
            const Node* left = internal.left().get();
            const Size left_length = node_length(left);
            if (index < left_length) {
                node = left;
            } else {
                index -= left_length;
                node = internal.right().get();
            }
        }
        return static_cast<const LeafNode&>(*node).text()[index];
    }

    NodePtr root_;
};

inline Rope concat_rope(const Rope& left, const Rope& right) {
    if (!left.root_) {
        return right;
    }
    if (!right.root_) {
        return left;
    }
    return Rope(join_nodes(left.root_, right.root_));
}

inline Rope operator+(const Rope& left, const Rope& right) {
    return concat_rope(left, right);
}

inline Rope concat(const Rope& left, const Rope& right) {
    return concat_rope(left, right);
}

class Reader {
public:
    explicit Reader(const Rope& rope) : rope_(rope) {}

    Reader(const Reader&) = default;
    Reader(Reader&&) noexcept = default;
    Reader& operator=(const Reader&) = default;
    Reader& operator=(Reader&&) noexcept = default;
    ~Reader() = default;

    Size tell() const noexcept {
        return position_;
    }

    Size remaining() const noexcept {
        return rope_.size() - position_;
    }

    bool eof() const noexcept {
        return position_ == rope_.size();
    }

    void seek(Size position) {
        if (position > rope_.size()) {
            throw std::out_of_range("reader seek position is out of range");
        }
        position_ = position;
    }

    char peek() const {
        if (eof()) {
            throw std::out_of_range("reader is at end of rope");
        }
        return rope_.at(position_);
    }

    char read_char() {
        const char result = peek();
        ++position_;
        return result;
    }

    bool next(char& result) noexcept {
        if (eof()) {
            return false;
        }
        result = rope_.operator[](position_);
        ++position_;
        return true;
    }

    std::string read(Size count) {
        const Size available = remaining();
        count = std::min(count, available);
        std::string result;
        result.reserve(count);
        append_range(rope_.root_.get(), position_, count, result);
        position_ += count;
        return result;
    }

    std::string read_all() {
        return read(remaining());
    }

private:
    Rope rope_;
    Size position_ = 0;
};

inline Reader Rope::reader() const {
    return Reader(*this);
}

struct StructureReport {
    bool valid = true;
    std::string error;
    Size node_references = 0;
    Size leaf_references = 0;
    int maximum_depth = 0;
};

inline StructureReport validate_structure(const Rope& rope) {
    StructureReport report;

    auto visit = [&](const Node* node, int depth, auto&& self)
        -> std::pair<Size, int> {
        if (node == nullptr) {
            report.valid = false;
            report.error = "null rope node";
            return {0, 0};
        }

        ++report.node_references;
        report.maximum_depth = std::max(report.maximum_depth, depth);

        if (is_leaf_node(*node)) {
            ++report.leaf_references;
            const LeafNode& leaf = static_cast<const LeafNode&>(*node);
            if (node->length != leaf.text().size() || node->height != 1) {
                report.valid = false;
                report.error = "leaf metadata mismatch";
            }
            return {node->length, node->height};
        }

        const InternalNode& internal =
            static_cast<const InternalNode&>(*node);
        if (!internal.left() || !internal.right()) {
            report.valid = false;
            report.error = "internal node has a null child";
            return {0, node->height};
        }

        auto [left_length, left_height] =
            self(internal.left().get(), depth + 1, self);
        auto [right_length, right_height] =
            self(internal.right().get(), depth + 1, self);

        if (node->length != left_length + right_length) {
            report.valid = false;
            report.error = "internal length mismatch";
        }
        const int expected_height =
            1 + std::max(left_height, right_height);
        if (node->height != expected_height) {
            report.valid = false;
            report.error = "internal height mismatch";
        }
        if (std::abs(left_height - right_height) > 1) {
            report.valid = false;
            report.error = "AVL balance violation";
        }
        return {node->length, node->height};
    };

    if (rope.debug_root() != nullptr) {
        auto [length, height] = visit(rope.debug_root(), 1, visit);
        if (length != rope.size()) {
            report.valid = false;
            report.error = "root length mismatch";
        }
        (void)height;
    }

    return report;
}

} // namespace rope

namespace text_rope = rope;
