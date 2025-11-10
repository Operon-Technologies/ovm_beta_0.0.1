#include <cstdint>
#include <unordered_map>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <random>

enum class AccessPattern {
    SEQUENTIAL, STRIDED, RANDOM, POINTER_CHASE
};

struct DFA {
    AccessPattern state = AccessPattern::SEQUENTIAL;
    uint64_t last_addr = 0;
    uint64_t stride = 0;
    int stride_count = 0;
    const uint64_t CACHE_LINE = 64;

    void feed(uint64_t addr) {
        if (last_addr == 0) { last_addr = addr; return; }
        int64_t diff = addr - last_addr;
        int64_t abs_diff = std::abs(diff);

        if (abs_diff < CACHE_LINE) {
            state = AccessPattern::SEQUENTIAL;
        }
        else if (abs_diff % CACHE_LINE == 0) {
            if (stride == 0) stride = abs_diff;
            if (abs_diff == stride) {
                stride_count++;
                if (stride_count > 5) state = AccessPattern::STRIDED;
            } else {
                state = AccessPattern::RANDOM;
            }
        }
        else {
            state = AccessPattern::RANDOM;
        }
        last_addr = addr;
    }

    AccessPattern get_pattern() const { return state; }
    float spatial_locality() const {
        switch (state) {
            case AccessPattern::SEQUENTIAL: return 1.0f;
            case AccessPattern::STRIDED:    return 0.7f;
            case AccessPattern::RANDOM:     return 0.1f;
            default:                        return 0.1f;
        }
    }
};

struct ReuseDistance {
    std::unordered_map<uint64_t, uint32_t> last_access;
    std::vector<uint32_t> distances;
    uint32_t timestamp = 0;
    const uint64_t CACHE_LINE = 64;

    void feed(uint64_t addr) {
        uint64_t line = addr >> 6;
        auto it = last_access.find(line);
        if (it != last_access.end()) {
            uint32_t d = timestamp - it->second;
            distances.push_back(d);
        }
        last_access[line] = ++timestamp;
    }

    float mean_reuse_distance() const {
        if (distances.empty()) return INFINITY;
        uint64_t sum = 0;
        for (auto d : distances) sum += d;
        return static_cast<float>(sum) / distances.size();
    }

    float temporal_locality(uint32_t cache_size) const {
        float mu = mean_reuse_distance();
        return std::exp(-mu / cache_size);
    }
};

struct Roofline {
    double peak_flops = 1e12;      // 1 TFLOPS
    double peak_bw = 1e11;         // 100 GB/s
    uint64_t flops = 0;
    uint64_t bytes_accessed = 0;

    void add_kernel(uint64_t f, uint64_t b) {
        flops += f;
        bytes_accessed += b;
    }

    double arithmetic_intensity() const {
        return bytes_accessed == 0 ? 0 : static_cast<double>(flops) / bytes_accessed;
    }

    double ridge_point() const { return peak_flops / peak_bw; }
    bool is_memory_bound() const { return arithmetic_intensity() < ridge_point(); }
};

struct DataProfile {
    AccessPattern pattern;
    float spatial_locality;
    float mean_reuse;
    float temporal_locality;
    double ai;
    bool memory_bound;
    uint32_t optimal_cache_level;
    float priority_score;

    void compute_priority(float w1 = 0.4f, float w2 = 0.4f, float w3 = 0.2f) {
        float ai_factor = std::min(ai / 10.0, 1.0);
        priority_score = w1 * spatial_locality + w2 * temporal_locality + w3 * ai_factor;
    }
};

class DiscoverEngine {
    DFA dfa;
    ReuseDistance rd;
    Roofline roofline;
    uint32_t l1_size = 32768;  // 32KB

public:
    void on_memory_access(uint64_t addr, uint64_t flops = 0, uint64_t bytes = 64) {
        dfa.feed(addr);
        rd.feed(addr);
        roofline.add_kernel(flops, bytes);
    }

    DataProfile finalize() {
        DataProfile profile;
        profile.pattern = dfa.get_pattern();
        profile.spatial_locality = dfa.spatial_locality();
        profile.mean_reuse = rd.mean_reuse_distance();
        profile.temporal_locality = rd.temporal_locality(l1_size);
        profile.ai = roofline.arithmetic_intensity();
        profile.memory_bound = roofline.is_memory_bound();

        // FIXED: Properly account for cache line size in reuse distance
        profile.optimal_cache_level = (profile.mean_reuse * 64 < l1_size) ? 32768 : 8 * 1024 * 1024;
        
        profile.compute_priority();
        return profile;
    }
};

void simulate_medical_image_segmentation(DiscoverEngine& engine, int size = 64) {
    const uint64_t base_addr = 0x20000000;
    const int kernel_size = 3;
    const int padding = 1;
    const int stride = 1;

    // Simulate sparse volume: 80% zeros (air), 20% tissue
    std::random_device rd;
    std::mt19937 gen(rd());
    std::bernoulli_distribution dist(0.8);  // 80% zero

    // Simulate 3D convolution: O(n³) with strided access
    for (int z = padding; z < size - padding; z++) {
        for (int y = padding; y < size - padding; y++) {
            for (int x = padding; x < size - padding; x++) {
                if (dist(gen)) continue;  // 80% sparsity: skip zero voxels

                // 3×3×3 kernel: 27 loads, 27 multiplications, 27 additions
                // AI = (27 mul + 27 add) / (27 * 2 bytes) = 54/54 = 1.0 FLOPS/byte
                for (int kz = -1; kz <= 1; kz++) {
                    for (int ky = -1; ky <= 1; ky++) {
                        for (int kx = -1; kx <= 1; kx++) {
                            int nx = x + kx;
                            int ny = y + ky;
                            int nz = z + kz;
                            // Row-major order: x changes fastest, then y, then z
                            uint64_t addr = base_addr + (nz * size * size + ny * size + nx) * 2;  // FP16 = 2 bytes
                            engine.on_memory_access(addr, 2, 2);  // 1 mul + 1 add per tap
                        }
                    }
                }
            }
        }
    }
}

int main() {
    DiscoverEngine engine;
    std::cout << "Simulating 64×64×64 medical image segmentation..." << std::endl;
    simulate_medical_image_segmentation(engine, 64);

    DataProfile profile = engine.finalize();

    std::cout << "\n=== MEDICAL IMAGE DISCOVER RESULT ===\n";
    std::cout << "Pattern: ";
    switch (profile.pattern) {
        case AccessPattern::SEQUENTIAL: std::cout << "SEQUENTIAL"; break;
        case AccessPattern::STRIDED:    std::cout << "STRIDED"; break;
        case AccessPattern::RANDOM:     std::cout << "RANDOM"; break;
    }
    std::cout << " (Expected: SEQUENTIAL for row-major access)\n";
    
    std::cout << "Spatial Locality: " << profile.spatial_locality << " (1.0 = best)\n";
    std::cout << "Mean Reuse Distance: " << profile.mean_reuse << " cache lines\n";
    std::cout << "Temporal Locality: " << profile.temporal_locality << " (1.0 = best)\n";
    std::cout << "AI: " << profile.ai << " FLOPS/byte (Expected: ~1.0 for 3×3×3 conv)\n";
    std::cout << "Memory-Bound: " << (profile.memory_bound ? "YES" : "NO") << " (Expected: YES for AI=1.0)\n";
    std::cout << "Optimal Cache: " << ((profile.optimal_cache_level == 32768) ? "L1" : "L3") << "\n";
    std::cout << "Priority Score: " << profile.priority_score << " (higher = better for optimization)\n";

    // Calculate expected tile size for L1: B = √(L1_size / (3 arrays * bytes_per_element))
    // For 3 arrays (input, output, kernel) and FP16 (2 bytes):
    double B = std::sqrt(32768.0 / (3 * 2));
    std::cout << "\n[OPTIMIZATION HINT] For 3D convolution:\n";
    std::cout << "- Use tile size B ≈ " << static_cast<int>(B) << " for L1 tiling\n";
    std::cout << "- Prefetch next tile while processing current one\n";
    std::cout << "- Expected speedup: 4-8× for medical volumes\n";

    return 0;
}
