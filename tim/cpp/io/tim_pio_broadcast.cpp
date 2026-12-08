// Internal to TIM::pio. See tim_pio_broadcast.hpp.

#include "io/tim_pio_broadcast.hpp"

#include <climits>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace TIM::pio::detail {

namespace {

// Packs a file's header into a buffer of bytes, so the first I/O rank can send
// it to the other compute ranks in one MPI message. Unpacker reads the values
// back in the order Packer wrote them.
class Packer {
  public:
    std::vector<char> bytes;

    void put(const std::int64_t x) { raw(&x, sizeof x); }
    void put(const std::string& s) {
        put(static_cast<std::int64_t>(s.size()));
        raw(s.data(), s.size());
    }
    template <class T>
    void put(const std::vector<T>& xs) {
        put(static_cast<std::int64_t>(xs.size()));
        raw(xs.data(), xs.size() * sizeof(T));
    }
    void put(const std::vector<Attribute>& attributes) {
        put(static_cast<std::int64_t>(attributes.size()));
        for (const Attribute& a : attributes) {
            put(a.name);
            put(static_cast<std::int64_t>(a.value.index()));
            std::visit(
                [this](const auto& value) {
                    if constexpr (!std::is_same_v<std::decay_t<decltype(value)>, std::monostate>) {
                        put(value);
                    }
                },
                a.value);
        }
    }
    void put(const FileHeader& h) {
        put(static_cast<std::int64_t>(h.dimensions.size()));
        for (const Dimension& d : h.dimensions) {
            put(d.name);
            put(d.length);
            put(std::int64_t{d.is_record});
        }
        put(static_cast<std::int64_t>(h.variables.size()));
        for (const Variable& v : h.variables) {
            put(v.name);
            put(static_cast<std::int64_t>(v.type));
            put(v.dims);
            put(v.attributes);
        }
        put(h.attributes);
    }

  private:
    void raw(const void* p, const std::size_t n) {
        const auto* c = static_cast<const char*>(p);
        bytes.insert(bytes.end(), c, c + n);
    }
};

class Unpacker {
  public:
    explicit Unpacker(const std::vector<char>& bytes) : bytes_(bytes) {}

    std::int64_t get_int() {
        std::int64_t x = 0;
        raw(&x, sizeof x);
        return x;
    }
    std::string get_string() {
        std::string s(static_cast<std::size_t>(get_int()), '\0');
        raw(s.data(), s.size());
        return s;
    }
    template <class T>
    std::vector<T> get_vector() {
        std::vector<T> xs(static_cast<std::size_t>(get_int()));
        raw(xs.data(), xs.size() * sizeof(T));
        return xs;
    }
    std::vector<Attribute> get_attributes() {
        std::vector<Attribute> attributes(static_cast<std::size_t>(get_int()));
        for (Attribute& a : attributes) {
            a.name = get_string();
            switch (get_int()) {
                case 1:
                    a.value = get_string();
                    break;
                case 2:
                    a.value = get_vector<int>();
                    break;
                case 3:
                    a.value = get_vector<float>();
                    break;
                case 4:
                    a.value = get_vector<double>();
                    break;
                default:
                    break;
            }
        }
        return attributes;
    }
    FileHeader get_header() {
        FileHeader h;
        h.dimensions.resize(static_cast<std::size_t>(get_int()));
        for (Dimension& d : h.dimensions) {
            d.name = get_string();
            d.length = get_int();
            d.is_record = get_int() != 0;
        }
        h.variables.resize(static_cast<std::size_t>(get_int()));
        for (Variable& v : h.variables) {
            v.name = get_string();
            v.type = static_cast<DataType>(get_int());
            v.dims = get_vector<int>();
            v.attributes = get_attributes();
        }
        h.attributes = get_attributes();
        return h;
    }

  private:
    void raw(void* p, const std::size_t n) {
        std::memcpy(p, bytes_.data() + at_, n);
        at_ += n;
    }
    const std::vector<char>& bytes_;
    std::size_t at_ = 0;
};

}  // namespace

std::optional<FoundFile> broadcast_found_file(const MPI_Comm comm, const std::optional<FoundFile>& found,
                                              const Where& where) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    // The format comes first, and a format of 0 means there is no file.
    // PIOc_inq_format never gives 0 for a file it opened.
    Packer packer;
    if (rank == 0) {
        if (found) {
            packer.put(std::int64_t{found->format});
            packer.put(found->header);
        } else {
            packer.put(std::int64_t{0});
        }
    }
    std::int64_t size = static_cast<std::int64_t>(packer.bytes.size());
    MPI_Bcast(&size, 1, MPI_INT64_T, 0, comm);
    if (size > INT_MAX) {
        fail(where, "the file's header is 2 GiB or more.");
    }
    packer.bytes.resize(static_cast<std::size_t>(size));
    MPI_Bcast(packer.bytes.data(), static_cast<int>(size), MPI_CHAR, 0, comm);

    Unpacker unpacker(packer.bytes);
    const std::int64_t format = unpacker.get_int();
    if (format == 0) {
        return std::nullopt;
    }
    FoundFile result;
    result.format = static_cast<int>(format);
    result.header = unpacker.get_header();
    return result;
}

}  // namespace TIM::pio::detail
