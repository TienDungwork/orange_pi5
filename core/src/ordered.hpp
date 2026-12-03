// Python dict / collections.Counter semantics in C++: iteration in insertion order (assigning an existing key keeps
// its place, pop + set moves it to the end). The rules iterate their per-track state and compare ties the way the
// Python runner does (first inserted wins), so the port keeps that order instead of std::map's key order.
#pragma once

#include <algorithm>
#include <iterator>
#include <list>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace aibox {

template <class K, class V>
class OrderedDict {
public:
    using value_type = std::pair<K, V>;
    using List = std::list<value_type>;
    using iterator = typename List::iterator;
    using const_iterator = typename List::const_iterator;

    OrderedDict() = default;
    OrderedDict(const OrderedDict& o) { *this = o; }
    OrderedDict& operator=(const OrderedDict& o) {
        if (this == &o) return *this;
        clear();
        for (const auto& kv : o.items_) set(kv.first, kv.second);
        return *this;
    }
    OrderedDict(OrderedDict&&) = default;
    OrderedDict& operator=(OrderedDict&&) = default;

    iterator begin() { return items_.begin(); }
    iterator end() { return items_.end(); }
    const_iterator begin() const { return items_.begin(); }
    const_iterator end() const { return items_.end(); }
    size_t size() const { return items_.size(); }
    bool empty() const { return items_.empty(); }
    void clear() {
        items_.clear();
        index_.clear();
    }

    iterator find(const K& k) {
        auto it = index_.find(k);
        return it == index_.end() ? items_.end() : it->second;
    }
    const_iterator find(const K& k) const {
        auto it = index_.find(k);
        return it == index_.end() ? items_.end() : const_iterator(it->second);
    }
    size_t count(const K& k) const { return index_.count(k); }
    bool contains(const K& k) const { return index_.count(k) > 0; }

    // d[k] (inserts a default value at the end when missing)
    V& operator[](const K& k) {
        auto it = index_.find(k);
        if (it != index_.end()) return it->second->second;
        items_.emplace_back(k, V());
        auto li = std::prev(items_.end());
        index_.emplace(k, li);
        return li->second;
    }
    V& set(const K& k, V v) {
        V& slot = (*this)[k];
        slot = std::move(v);
        return slot;
    }
    // d.setdefault(k, v)
    V& setdefault(const K& k, V v) {
        auto it = index_.find(k);
        if (it != index_.end()) return it->second->second;
        return set(k, std::move(v));
    }
    const V* get(const K& k) const {
        auto it = index_.find(k);
        return it == index_.end() ? nullptr : &it->second->second;
    }
    V* get(const K& k) {
        auto it = index_.find(k);
        return it == index_.end() ? nullptr : &it->second->second;
    }
    V get_or(const K& k, V def) const {
        const V* v = get(k);
        return v ? *v : def;
    }
    const V& at(const K& k) const { return index_.at(k)->second; }
    V& at(const K& k) { return index_.at(k)->second; }

    size_t erase(const K& k) {
        auto it = index_.find(k);
        if (it == index_.end()) return 0;
        items_.erase(it->second);
        index_.erase(it);
        return 1;
    }
    iterator erase(iterator it) {
        index_.erase(it->first);
        return items_.erase(it);
    }
    // d.pop(k, None)
    std::optional<V> pop(const K& k) {
        auto it = index_.find(k);
        if (it == index_.end()) return std::nullopt;
        V v = std::move(it->second->second);
        items_.erase(it->second);
        index_.erase(it);
        return v;
    }
    std::vector<K> keys() const {
        std::vector<K> out;
        out.reserve(items_.size());
        for (const auto& kv : items_) out.push_back(kv.first);
        return out;
    }
    // remove every entry for which pred(key, value) is true (order of the rest kept)
    template <class P>
    void erase_if(P pred) {
        for (auto it = items_.begin(); it != items_.end();) {
            if (pred(it->first, it->second)) {
                index_.erase(it->first);
                it = items_.erase(it);
            } else {
                ++it;
            }
        }
    }

private:
    List items_;
    std::map<K, iterator> index_;
};

// collections.Counter (float weights): += in insertion order, most_common sorted by value, ties = insertion order
template <class K>
class Counter : public OrderedDict<K, double> {
public:
    double total() const {  // sum(c.values()) in insertion order (same float result as Python)
        double s = 0;
        for (const auto& kv : *this) s += kv.second;
        return s;
    }
    std::vector<std::pair<K, double>> most_common() const {
        std::vector<std::pair<K, double>> v(this->begin(), this->end());
        std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        return v;
    }
    void update(const Counter& o) {  // Counter.update(other): adds counts
        for (const auto& kv : o) (*this)[kv.first] += kv.second;
    }
    double value(const K& k) const { return this->get_or(k, 0.0); }
};

}  // namespace aibox
