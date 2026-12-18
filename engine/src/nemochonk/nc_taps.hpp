// engine/src/nemochonk/nc_taps.hpp - writer for the "nc-taps-1" parity dump (terminal/ref/nc_taps.py reads it).
//
// One directory per run: <name>.bin (raw little-endian f32 or i32, C order) + manifest.json listing each tap's
// dtype, shape and the token positions of its first axis. The fp32 reference (terminal/ref/nemochonk_ref.py)
// writes the same names, and terminal/tools/nc_compare.py compares the two tap by tap.
#pragma once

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
               const std::vector<int64_t>& shape, int first_pos) {
        if (!active()) return;
        size_t n = 1;
        for (int64_t s : shape) n *= (size_t)s;
        std::ofstream ofs(dir_ + "/" + name + ".bin", std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(data), (std::streamsize)(n * elem));
        entries_[name] = Entry{dtype, shape, first_pos};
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
    std::map<std::string, Entry> entries_;
};

}  // namespace strata::nemochonk
