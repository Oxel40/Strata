// engine/src/nemochonk/nc_taps.hpp - writer for the "nc-taps-1" parity dump (terminal/ref/nc_taps.py reads it).
//
// One directory per run: <name>.bin (raw little-endian f32 or i32, C order) + manifest.json listing each tap's
// dtype, shape and the token positions of its first axis. The fp32 reference (terminal/ref/nemochonk_ref.py)
// writes the same names, and terminal/tools/nc_compare.py compares the two tap by tap.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace strata::nemochonk {

class NcTapDump {
public:
    bool open(const std::string& dir, const std::string& impl_meta) {
        dir_ = dir;
        meta_ = impl_meta;
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        return !ec;
    }
    bool active() const { return !dir_.empty(); }
    // Keep only rows at token position >= pos (--dump-rows N: the last N prompt positions). `tokens`, `greedy`,
    // `logits` and `*.topk_ids` are always written whole. A later call for the same tap appends its rows when they continue it
    // (prefill chunks), and otherwise replaces it.
    void set_keep_from(int pos) { keep_from_ = pos; }
    int keep_from() const { return keep_from_; }
    // --dump-only a,b: write only taps whose name is one of these or ends in ".<one of these>" (empty = all)
    void set_only(const std::string& csv) {
        only_.clear();
        size_t i = 0;
        while (i <= csv.size()) {
            size_t j = csv.find(',', i);
            if (j == std::string::npos) j = csv.size();
            if (j > i) only_.push_back(csv.substr(i, j - i));
            i = j + 1;
        }
    }
    bool wanted(const std::string& name) const {
        if (only_.empty()) return true;
        for (const auto& o : only_) {
            if (name == o) return true;
            if (name.size() > o.size() + 1 && name.compare(name.size() - o.size(), o.size(), o) == 0 &&
                name[name.size() - o.size() - 1] == '.') return true;
        }
        return false;
    }

    void put_f32(const std::string& name, const float* data, const std::vector<int64_t>& shape, int first_pos) {
        write(name, "f32", data, sizeof(float), shape, first_pos);
    }
    void put_i32(const std::string& name, const int32_t* data, const std::vector<int64_t>& shape, int first_pos) {
        write(name, "i32", data, sizeof(int32_t), shape, first_pos);
    }

private:
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        int first_pos = 0;
    };

    void write(const std::string& name, const char* dtype, const void* data, size_t elem,
               std::vector<int64_t> shape, int first_pos) {
        if (!active() || shape.empty() || !wanted(name)) return;
        size_t row = 1;
        for (size_t i = 1; i < shape.size(); ++i) row *= (size_t)shape[i];
        int64_t r0 = 0;
        // topk_ids are small and the reference's --force-routing needs them at every position
        const bool whole = (name == "tokens" || name == "greedy" || name == "logits" ||
                            (name.size() > 9 && name.compare(name.size() - 9, 9, ".topk_ids") == 0));
        if (!whole && first_pos < keep_from_) r0 = std::min<int64_t>(shape[0], (int64_t)keep_from_ - first_pos);
        if (r0 >= shape[0]) return;
        const int pos0 = first_pos + (int)r0;
        const int64_t nrows = shape[0] - r0;
        const char* src = reinterpret_cast<const char*>(data) + (size_t)r0 * row * elem;
        auto it = entries_.find(name);
        const bool append = it != entries_.end() && it->second.dtype == dtype && it->second.shape.size() == shape.size() &&
                            std::equal(shape.begin() + 1, shape.end(), it->second.shape.begin() + 1) &&
                            it->second.first_pos + it->second.shape[0] == pos0;
        std::ofstream ofs(dir_ + "/" + name + ".bin", std::ios::binary | (append ? std::ios::app : std::ios::trunc));
        ofs.write(src, (std::streamsize)((size_t)nrows * row * elem));
        if (append) {
            it->second.shape[0] += nrows;
        } else {
            shape[0] = nrows;
            entries_[name] = Entry{dtype, shape, pos0};
        }
        write_manifest();
    }

    void write_manifest() const {
        std::ofstream m(dir_ + "/manifest.json");
        m << "{\"format\": \"nc-taps-1\", \"meta\": " << (meta_.empty() ? "{}" : meta_) << ", \"taps\": {";
        bool first = true;
        for (const auto& [name, e] : entries_) {
            m << (first ? "\n" : ",\n") << " \"" << name << "\": {\"file\": \"" << name << ".bin\", \"dtype\": \""
              << e.dtype << "\", \"shape\": [";
            for (size_t i = 0; i < e.shape.size(); ++i) m << (i ? ", " : "") << e.shape[i];
            m << "], \"rows\": [";
            const int64_t rows = e.shape.empty() ? 0 : e.shape[0];
            for (int64_t r = 0; r < rows; ++r) m << (r ? ", " : "") << (e.first_pos + r);
            m << "]}";
            first = false;
        }
        m << "\n}}\n";
    }

    std::string dir_;
    std::string meta_;
    int keep_from_ = 0;
    std::vector<std::string> only_;
    std::map<std::string, Entry> entries_;
};

}  // namespace strata::nemochonk
