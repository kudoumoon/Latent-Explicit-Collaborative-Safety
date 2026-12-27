// Independent FP64 distance to a two-sided triangle soup. All queries are local
// to one rigid body. No trajectory interpolation, solid fill, or radius here.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace {
struct Vec {
    double x, y, z;
    Vec operator+(Vec v) const { return {x + v.x, y + v.y, z + v.z}; }
    Vec operator-(Vec v) const { return {x - v.x, y - v.y, z - v.z}; }
    Vec operator*(double s) const { return {x * s, y * s, z * s}; }
    double dot(Vec v) const { return x * v.x + y * v.y + z * v.z; }
    double norm2() const { return dot(*this); }
    Vec cross(Vec v) const {
        return {y * v.z - z * v.y, z * v.x - x * v.z, x * v.y - y * v.x};
    }
    double coord(int i) const { return i == 0 ? x : i == 1 ? y : z; }
};

struct Axis {
    Vec lower;
    double upper_z;  // equal heights for a point

    double to_point2(Vec p) const {
        double z = std::clamp(p.z, lower.z, upper_z);
        return (p - Vec{lower.x, lower.y, z}).norm2();
    }

    double to_edge2(Vec a, Vec b) const {
        Vec e = b - a;
        if (e.norm2() == 0) return to_point2(a);
        auto at = [&](double t) {
            return to_point2(a + e * std::clamp(t, 0.0, 1.0));
        };
        // The squared distance on the edge is C1 and piecewise quadratic.
        // Its minimum is at an endpoint or a stationary point of a piece.
        // Clamping the three unconstrained minimizers also covers endpoints.
        Vec r = lower - a;
        double best = at(r.dot(e) / e.norm2());
        if (upper_z == lower.z) return best;
        r.z = upper_z - a.z;
        best = std::min(best, at(r.dot(e) / e.norm2()));
        double xy2 = e.x * e.x + e.y * e.y;
        if (xy2 > 0) best = std::min(best, at((r.x * e.x + r.y * e.y) / xy2));
        return best;
    }
};

struct Triangle {
    Vec a, b, c;
    double centroid(int i) const {
        return (a.coord(i) + b.coord(i) + c.coord(i)) / 3;
    }

    double distance2(const Axis &q) const {
        Vec n = (b - a).cross(c - a);
        double n2 = n.norm2();
        if (n2 > 0) {
            // Find the axis point nearest the infinite plane. The oriented
            // edge tests are invariant under projection onto that plane.
            Vec p = q.lower;
            double d = (p - a).dot(n);
            if (q.upper_z != p.z) {
                Vec top{p.x, p.y, q.upper_z};
                double u = (top - a).dot(n);
                if ((d < 0 && u > 0) || (d > 0 && u < 0)) {
                    p.z += (top.z - p.z) * (d / (d - u));
                    d = 0;
                } else if (std::abs(u) < std::abs(d)) {
                    p = top;
                    d = u;
                }
            }
            if (n.cross(b - a).dot(p - a) >= 0 &&
                n.cross(c - b).dot(p - b) >= 0 &&
                n.cross(a - c).dot(p - c) >= 0) {
                return d * d / n2;
            }
        }
        // Also covers collinear/repeated vertices and a parallel axis whose
        // projection overlaps the triangle only in the middle of the axis.
        return std::min({q.to_edge2(a, b), q.to_edge2(b, c), q.to_edge2(c, a)});
    }
};

struct Node {
    Vec lo, hi;
    size_t first, last, left = 0, right = 0;

    void include(Vec p) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }

    double bound2(const Axis &q) const {
        Vec p = q.lower;
        Vec gap{std::max({0., lo.x - p.x, p.x - hi.x}),
                std::max({0., lo.y - p.y, p.y - hi.y}),
                std::max({0., lo.z - q.upper_z, p.z - hi.z})};
        return gap.norm2();
    }
};

class Tree {
    std::vector<Triangle> faces;
    std::vector<Node> nodes;

    size_t build(size_t first, size_t last) {
        const size_t id = nodes.size();
        Node node{faces[first].a, faces[first].a, first, last};
        for (size_t i = first; i < last; ++i) {
            node.include(faces[i].a);
            node.include(faces[i].b);
            node.include(faces[i].c);
        }
        nodes.push_back(node);
        if (last - first > 4) {
            Vec size = node.hi - node.lo;
            int axis = size.x > size.y ? 0 : 1;
            if (size.z > size.coord(axis)) axis = 2;
            size_t mid = first + (last - first) / 2;
            auto before = [axis](const Triangle &a, const Triangle &b) {
                return a.centroid(axis) < b.centroid(axis);
            };
            std::nth_element(faces.begin() + first, faces.begin() + mid,
                             faces.begin() + last, before);
            nodes[id].left = build(first, mid);
            nodes[id].right = build(mid, last);
        }
        return id;
    }

    double visit(size_t id, const Axis &q, double best) const {
        const Node &node = nodes[id];
        if (!node.left) {
            for (size_t i = node.first; i < node.last; ++i)
                best = std::min(best, faces[i].distance2(q));
            return best;
        }
        size_t a = node.left, b = node.right;
        double da = nodes[a].bound2(q), db = nodes[b].bound2(q);
        if (db < da) {
            std::swap(a, b);
            std::swap(da, db);
        }
        if (da < best) best = visit(a, q, best);
        if (db < best) best = visit(b, q, best);
        return best;
    }

public:
    Tree(const double *t, size_t n) {
        faces.reserve(n);
        for (size_t i = 0; i < n; ++i, t += 9) {
            faces.push_back({{t[0], t[1], t[2]}, {t[3], t[4], t[5]}, {t[6], t[7], t[8]}});
        }
        build(0, n);
    }

    double distance(const Axis &q) const {
        return std::sqrt(visit(0, q, std::numeric_limits<double>::infinity()));
    }
};
}  // namespace

extern "C" int surface_distance(const double *t, size_t n, const double *q,
                                size_t count, int dims, double *out) noexcept {
    if (!n || (dims != 2 && dims != 3)) return 1;
    try {
        std::feclearexcept(FE_ALL_EXCEPT);
        Tree tree(t, n);
        for (size_t i = 0; i < count; ++i, q += dims) {
            Axis axis{{q[0], q[1], dims == 2 ? 0.7 : q[2]}, dims == 2 ? 1.3 : q[2]};
            out[i] = tree.distance(axis);
        }
        if (std::fetestexcept(FE_INVALID | FE_OVERFLOW | FE_UNDERFLOW | FE_DIVBYZERO))
            return 2;
        return 0;
    } catch (...) {
        return 3;  // never propagate a C++ exception through the C interface
    }
}
