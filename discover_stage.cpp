#include <cstdint>
#include <unordered_map>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <limits>

// ========================
// 1. DFA: Access Pattern Recognition with Markov Chains
// ========================

enum class AccessPattern {
    SEQUENTIAL,
    STRIDED,
    RANDOM,
    POINTER_CHASE,
    UNKNOWN
};

const char* pattern_to_string(AccessPattern p) {
    switch (p) {
        case AccessPattern::SEQUENTIAL: return "SEQUENTIAL";
        case AccessPattern::STRIDED: return "STRIDED";
        case AccessPattern::RANDOM: return "RANDOM";
        case AccessPattern::POINTER_CHASE: return "POINTER_CHASE";
        case AccessPattern::UNKNOWN: return "UNKNOWN";
    }
    return "UNKNOWN";
}

struct DFA {
    const uint64_t CACHE_LINE = 64;
    const size_t WINDOW_SIZE = 32;
    
    // State tracking
    AccessPattern current_state = AccessPattern::UNKNOWN;
    std::vector<AccessPattern> state_history;
    std::vector<int64_t> stride_history;
    std::vector<uint64_t> address_history;
    
    // Transition matrix: [from_state][to_state] = count
    std::unordered_map<AccessPattern, 
                      std::unordered_map<AccessPattern, uint32_t>> transitions;
    
    void feed(uint64_t addr) {
        address_history.push_back(addr);
        
        if (address_history.size() < 2) {
            current_state = AccessPattern::UNKNOWN;
            state_history.push_back(current_state);
            return;
        }
        
        // Compute stride
        int64_t stride = addr - address_history[address_history.size() - 2];
        stride_history.push_back(stride);
        
        // Classify pattern
        current_state = classify_current_pattern();
        state_history.push_back(current_state);
        
        // Update transition matrix
        if (state_history.size() >= 2) {
            AccessPattern prev = state_history[state_history.size() - 2];
            AccessPattern curr = state_history[state_history.size() - 1];
            transitions[prev][curr]++;
        }
    }
    
    AccessPattern classify_current_pattern() {
        if (stride_history.size() < 2) return AccessPattern::UNKNOWN;
        
        // Use sliding window for recent behavior
        size_t start = stride_history.size() > WINDOW_SIZE ? 
                       stride_history.size() - WINDOW_SIZE : 0;
        size_t window_len = stride_history.size() - start;
        
        if (window_len < 2) return AccessPattern::UNKNOWN;
        
        // Check for pointer chasing first (addresses form chains)
        if (is_pointer_chase_pattern()) {
            return AccessPattern::POINTER_CHASE;
        }
        
        // Calculate stride statistics
        double mean = 0.0;
        for (size_t i = start; i < stride_history.size(); i++) {
            mean += std::abs(stride_history[i]);
        }
        mean /= window_len;
        
        double variance = 0.0;
        for (size_t i = start; i < stride_history.size(); i++) {
            double diff = std::abs(stride_history[i]) - mean;
            variance += diff * diff;
        }
        variance /= window_len;
        
        double std_dev = std::sqrt(variance);
        double cv = std_dev / (mean + 1e-9);  // Coefficient of variation
        
        // Classification based on coefficient of variation
        if (cv < 0.1) {
            // Very regular pattern
            if (mean < CACHE_LINE) {
                return AccessPattern::SEQUENTIAL;
            } else {
                return AccessPattern::STRIDED;
            }
        } else if (cv < 0.3) {
            // Moderately regular
            return AccessPattern::STRIDED;
        } else {
            // High variance = random
            return AccessPattern::RANDOM;
        }
    }
    
    bool is_pointer_chase_pattern() const {
        // Detect if addresses are scattered with no regular pattern
        // and have low spatial locality
        if (stride_history.size() < 10) return false;
        
        size_t large_jumps = 0;
        for (size_t i = stride_history.size() > 20 ? stride_history.size() - 20 : 0; 
             i < stride_history.size(); i++) {
            if (std::abs(stride_history[i]) > CACHE_LINE * 16) {
                large_jumps++;
            }
        }
        
        size_t recent_count = std::min<size_t>(20, stride_history.size());
        return static_cast<float>(large_jumps) / recent_count > 0.5f;
    }
    
    // Transition probability P[from][to]
    float transition_probability(AccessPattern from, AccessPattern to) const {
        auto it = transitions.find(from);
        if (it == transitions.end()) return 0.0f;
        
        uint32_t total = 0;
        for (const auto& [_, count] : it->second) {
            total += count;
        }
        if (total == 0) return 0.0f;
        
        auto to_it = it->second.find(to);
        if (to_it == it->second.end()) return 0.0f;
        
        return static_cast<float>(to_it->second) / total;
    }
    
    // Stationary distribution π (long-term pattern frequencies)
    std::unordered_map<AccessPattern, float> stationary_distribution() const {
        std::unordered_map<AccessPattern, uint32_t> counts;
        for (auto p : state_history) {
            counts[p]++;
        }
        
        std::unordered_map<AccessPattern, float> pi;
        float total = state_history.size();
        for (const auto& [pattern, count] : counts) {
            pi[pattern] = count / total;
        }
        return pi;
    }
    
    float spatial_locality() const {
        auto pi = stationary_distribution();
        
        // Weighted average based on pattern distribution
        float locality = 0.0f;
        locality += pi[AccessPattern::SEQUENTIAL] * 1.0f;
        locality += pi[AccessPattern::STRIDED] * 0.7f;
        locality += pi[AccessPattern::RANDOM] * 0.2f;
        locality += pi[AccessPattern::POINTER_CHASE] * 0.1f;
        
        return locality;
    }
};

// ========================
// 2. Reuse Distance (Mattson's Stack Algorithm)
// ========================

struct ReuseDistance {
    const uint64_t CACHE_LINE = 64;
    const size_t MAX_STACK_SIZE = 1000;
    
    std::vector<uint64_t> stack;  // LRU stack of cache lines
    std::vector<uint32_t> distances;  // Recorded distances
    std::unordered_map<uint64_t, size_t> stack_position;  // Fast lookup
    
    void feed(uint64_t addr) {
        uint64_t line = addr / CACHE_LINE;
        
        auto it = stack_position.find(line);
        
        if (it != stack_position.end()) {
            // REUSE! Distance = position in stack (number of unique lines)
            size_t distance = it->second;
            distances.push_back(static_cast<uint32_t>(distance));
            
            // Move to MRU position (top of stack)
            stack.erase(stack.begin() + distance);
            stack.insert(stack.begin(), line);
            
            // Update positions
            update_positions();
        } else {
            // COLD MISS
            distances.push_back(UINT32_MAX);  // Infinity
            
            // Add to MRU position
            stack.insert(stack.begin(), line);
            
            // Trim stack if too large
            if (stack.size() > MAX_STACK_SIZE) {
                uint64_t evicted = stack.back();
                stack.pop_back();
                stack_position.erase(evicted);
            }
            
            update_positions();
        }
    }
    
    void update_positions() {
        // Only update positions we care about (optimization)
        stack_position.clear();
        size_t limit = std::min<size_t>(stack.size(), 1000);
        for (size_t i = 0; i < limit; i++) {
            stack_position[stack[i]] = i;
        }
    }
    
    float mean_reuse_distance() const {
        if (distances.empty()) return std::numeric_limits<float>::infinity();
        
        uint64_t sum = 0;
        uint32_t finite_count = 0;
        
        for (auto d : distances) {
            if (d != UINT32_MAX) {
                sum += d;
                finite_count++;
            }
        }
        
        if (finite_count == 0) return std::numeric_limits<float>::infinity();
        return static_cast<float>(sum) / finite_count;
    }
    
    // Histogram H(d) = frequency of distance d
    std::unordered_map<uint32_t, uint32_t> histogram() const {
        std::unordered_map<uint32_t, uint32_t> H;
        for (auto d : distances) {
            H[d]++;
        }
        return H;
    }
    
    // Miss rate for cache of size C (in cache lines)
    float miss_rate(uint32_t cache_size_lines) const {
        if (distances.empty()) return 1.0f;
        
        uint32_t misses = 0;
        for (auto d : distances) {
            if (d >= cache_size_lines) {
                misses++;
            }
        }
        
        return static_cast<float>(misses) / distances.size();
    }
    
    // Find optimal cache size for target miss rate
    uint32_t optimal_cache_size_bytes(float target_miss_rate = 0.1f) const {
        if (distances.empty()) return 32768;  // Default L1
        
        // Binary search for smallest C where miss_rate(C) <= target
        uint32_t lo = 1, hi = 100000;
        
        while (lo < hi) {
            uint32_t mid = (lo + hi) / 2;
            if (miss_rate(mid) <= target_miss_rate) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        
        return lo * CACHE_LINE;  // Convert lines to bytes
    }
    
    // Temporal locality score (exponential decay model)
    float temporal_locality(uint32_t cache_size_bytes) const {
        float mu = mean_reuse_distance();
        if (!std::isfinite(mu)) return 0.0f;
        
        float cache_lines = static_cast<float>(cache_size_bytes) / CACHE_LINE;
        return std::exp(-mu / cache_lines);
    }
};

// ========================
// 3. Multi-Level Roofline Model
// ========================

struct CacheLevel {
    const char* name;
    uint32_t size_bytes;
    uint32_t latency_cycles;
    double bandwidth_bytes_per_sec;
};

struct RooflineKernel {
    uint64_t flops;
    uint64_t bytes_accessed;
    double ai;
    bool memory_bound;
    
    RooflineKernel(uint64_t f, uint64_t b, double ridge) 
        : flops(f), bytes_accessed(b) {
        ai = (bytes_accessed == 0) ? 0.0 : static_cast<double>(flops) / bytes_accessed;
        memory_bound = (ai < ridge);
    }
};

struct Roofline {
    double peak_flops = 1e12;  // 1 TFLOPS
    
    std::vector<CacheLevel> cache_levels = {
        {"L1", 32*1024, 4, 1e12},           // 1 TB/s
        {"L2", 256*1024, 12, 5e11},         // 500 GB/s
        {"L3", 8*1024*1024, 40, 2e11},      // 200 GB/s
        {"RAM", UINT32_MAX, 200, 1e11}      // 100 GB/s
    };
    
    std::vector<RooflineKernel> kernels;
    
    double ridge_point() const {
        // Use RAM bandwidth as baseline
        return peak_flops / cache_levels.back().bandwidth_bytes_per_sec;
    }
    
    void add_kernel(uint64_t flops, uint64_t bytes) {
        kernels.emplace_back(flops, bytes, ridge_point());
    }
    
    double aggregate_ai() const {
        if (kernels.empty()) return 0.0;
        
        uint64_t total_flops = 0;
        uint64_t total_bytes = 0;
        
        for (const auto& k : kernels) {
            total_flops += k.flops;
            total_bytes += k.bytes_accessed;
        }
        
        return (total_bytes == 0) ? 0.0 : static_cast<double>(total_flops) / total_bytes;
    }
    
    bool is_memory_bound() const {
        return aggregate_ai() < ridge_point();
    }
    
    // Determine effective memory level based on working set
    const CacheLevel* effective_level(uint32_t working_set_bytes,
                                     float miss_rate_l1 = 0.1f,
                                     float miss_rate_l2 = 0.2f) const {
        if (working_set_bytes < cache_levels[0].size_bytes && miss_rate_l1 < 0.1f) {
            return &cache_levels[0];  // L1
        } else if (working_set_bytes < cache_levels[1].size_bytes && miss_rate_l2 < 0.2f) {
            return &cache_levels[1];  // L2
        } else if (working_set_bytes < cache_levels[2].size_bytes) {
            return &cache_levels[2];  // L3
        } else {
            return &cache_levels[3];  // RAM
        }
    }
    
    double attainable_performance(const CacheLevel* level) const {
        double ai = aggregate_ai();
        return std::min(peak_flops, level->bandwidth_bytes_per_sec * ai);
    }
};

// ========================
// 4. Information Theory
// ========================

struct EntropyAnalysis {
    std::unordered_map<uint8_t, uint32_t> symbol_counts;
    uint32_t total = 0;
    
    void feed_byte(uint8_t byte) {
        symbol_counts[byte]++;
        total++;
    }
    
    // Shannon entropy H(X) = -Σ p(x) log₂ p(x)
    double shannon_entropy() const {
        if (total == 0) return 0.0;
        
        double H = 0.0;
        for (const auto& [symbol, count] : symbol_counts) {
            double p = static_cast<double>(count) / total;
            if (p > 0) {
                H -= p * std::log2(p);
            }
        }
        return H;
    }
    
    bool is_sparse() const {
        if (total == 0) return false;
        auto it = symbol_counts.find(0);
        if (it == symbol_counts.end()) return false;
        
        return (static_cast<double>(it->second) / total) > 0.5;
    }
    
    bool is_dna() const {
        // DNA: low entropy (≈2 bits) + few symbols
        double H = shannon_entropy();
        return (H > 1.5 && H < 2.5) && symbol_counts.size() < 10;
    }
    
    bool is_random() const {
        // High entropy (close to 8 bits for bytes)
        return shannon_entropy() > 6.0;
    }
};

// ========================
// 5. Complete Data Profile
// ========================

struct DataProfile {
    // From DFA
    AccessPattern pattern;
    float spatial_locality;
    std::unordered_map<AccessPattern, float> pattern_distribution;
    
    // From Reuse Distance
    float mean_reuse_distance;
    float temporal_locality;
    uint32_t optimal_cache_level_bytes;
    float miss_rate_l1;
    float miss_rate_l2;
    float miss_rate_l3;
    
    // From Roofline
    double arithmetic_intensity;
    bool memory_bound;
    const char* effective_memory_level;
    double attainable_perf_gflops;
    
    // From Entropy
    double entropy;
    bool is_sparse_data;
    bool is_dna_data;
    
    // Priority score for optimization
    float priority_score;
    
    void compute_priority() {
        // Current performance (0-1, higher is better)
        float current_perf = spatial_locality * temporal_locality * 
                            std::min(arithmetic_intensity / 10.0, 1.0);
        
        // Optimization headroom (1 - current_perf)
        float headroom = 1.0f - current_perf;
        
        // Pattern stability (from distribution variance)
        float max_prob = 0.0f;
        for (const auto& [_, prob] : pattern_distribution) {
            max_prob = std::max(max_prob, prob);
        }
        float stability = max_prob;  // High max_prob = stable pattern
        
        // Memory-bound workloads have higher priority
        float bottleneck_weight = memory_bound ? 2.0f : 1.0f;
        
        // Final priority: optimize what's slow, stable, and memory-bound
        priority_score = headroom * stability * bottleneck_weight;
    }
};

// ========================
// 6. DISCOVER ENGINE
// ========================

class DiscoverEngine {
private:
    DFA dfa;
    ReuseDistance reuse_dist;
    Roofline roofline;
    EntropyAnalysis entropy;
    
    uint32_t access_count = 0;

public:
    void on_memory_access(uint64_t addr, uint64_t flops = 0, uint64_t bytes = 64) {
        dfa.feed(addr);
        reuse_dist.feed(addr);
        roofline.add_kernel(flops, bytes);
        
        // Sample bytes for entropy analysis
        if (access_count % 100 == 0) {
            uint8_t sample_byte = static_cast<uint8_t>(addr & 0xFF);
            entropy.feed_byte(sample_byte);
        }
        
        access_count++;
    }
    
    DataProfile finalize() {
        DataProfile profile;
        
        // DFA results
        profile.pattern = dfa.current_state;
        profile.spatial_locality = dfa.spatial_locality();
        profile.pattern_distribution = dfa.stationary_distribution();
        
        // Reuse distance results
        profile.mean_reuse_distance = reuse_dist.mean_reuse_distance();
        profile.optimal_cache_level_bytes = reuse_dist.optimal_cache_size_bytes(0.1f);
        
        uint32_t l1_lines = 32768 / 64;
        uint32_t l2_lines = 262144 / 64;
        uint32_t l3_lines = 8388608 / 64;
        
        profile.miss_rate_l1 = reuse_dist.miss_rate(l1_lines);
        profile.miss_rate_l2 = reuse_dist.miss_rate(l2_lines);
        profile.miss_rate_l3 = reuse_dist.miss_rate(l3_lines);
        profile.temporal_locality = reuse_dist.temporal_locality(profile.optimal_cache_level_bytes);
        
        // Roofline results
        profile.arithmetic_intensity = roofline.aggregate_ai();
        profile.memory_bound = roofline.is_memory_bound();
        
        uint32_t working_set = access_count * 64;
        auto eff_level = roofline.effective_level(working_set, 
                                                  profile.miss_rate_l1,
                                                  profile.miss_rate_l2);
        profile.effective_memory_level = eff_level->name;
        profile.attainable_perf_gflops = roofline.attainable_performance(eff_level) / 1e9;
        
        // Entropy results
        profile.entropy = entropy.shannon_entropy();
        profile.is_sparse_data = entropy.is_sparse();
        profile.is_dna_data = entropy.is_dna();
        
        // Compute priority
        profile.compute_priority();
        
        return profile;
    }
    
    void print_statistics() const {
        std::cout << "\n=== DFA Transition Matrix ===\n";
        auto patterns = {AccessPattern::SEQUENTIAL, AccessPattern::STRIDED, 
                        AccessPattern::RANDOM, AccessPattern::POINTER_CHASE};
        
        for (auto from : patterns) {
            std::cout << pattern_to_string(from) << " -> ";
            for (auto to : patterns) {
                float prob = dfa.transition_probability(from, to);
                if (prob > 0.01f) {
                    std::cout << pattern_to_string(to) << ":" << prob << " ";
                }
            }
            std::cout << "\n";
        }
        
        std::cout << "\n=== Reuse Distance Histogram (top 10) ===\n";
        auto hist = reuse_dist.histogram();
        std::vector<std::pair<uint32_t, uint32_t>> sorted_hist(hist.begin(), hist.end());
        std::sort(sorted_hist.begin(), sorted_hist.end(), 
                 [](const auto& a, const auto& b) { return a.second > b.second; });
        
        for (size_t i = 0; i < std::min<size_t>(10, sorted_hist.size()); i++) {
            std::cout << "d=" << sorted_hist[i].first << ": " 
                     << sorted_hist[i].second << " times\n";
        }
    }
};

// ========================
// 7. DNA Smith-Waterman Simulation
// ========================

void simulate_smith_waterman(DiscoverEngine& engine, int n = 1000, int m = 1000) {
    uint64_t base_H = 0x10000000;
    uint64_t base_seq1 = 0x20000000;
    uint64_t base_seq2 = 0x30000000;
    
    std::cout << "Simulating Smith-Waterman: " << n << "x" << m << " alignment...\n";
    
    int progress_step = n / 10;
    if (progress_step == 0) progress_step = 1;
    
    for (int i = 1; i < n; i++) {
        if (i % progress_step == 0) {
            std::cout << "  Progress: " << (i * 100 / n) << "%\r" << std::flush;
        }
        
        for (int j = 1; j < m; j++) {
            uint64_t seq1_addr = base_seq1 + i;
            uint64_t seq2_addr = base_seq2 + j;
            engine.on_memory_access(seq1_addr, 0, 1);
            engine.on_memory_access(seq2_addr, 0, 1);
            
            uint64_t addr_diag = base_H + (i-1) * m * 4 + (j-1) * 4;
            uint64_t addr_up   = base_H + (i-1) * m * 4 + j * 4;
            uint64_t addr_left = base_H + i * m * 4 + (j-1) * 4;
            
            engine.on_memory_access(addr_diag, 2, 4);
            engine.on_memory_access(addr_up, 1, 4);
            engine.on_memory_access(addr_left, 1, 4);
            
            uint64_t addr_curr = base_H + i * m * 4 + j * 4;
            engine.on_memory_access(addr_curr, 3, 4);
        }
    }
    std::cout << "  Progress: 100%\n";
}

// ========================
// 8. CT Scan Reconstruction (OPTIMIZED)
// ========================

void simulate_ct_scan_reconstruction(DiscoverEngine& engine, int slices = 50, int width = 256, int height = 256) {
    std::cout << "Simulating CT Reconstruction: " << slices << " slices, " 
              << width << "x" << height << " resolution...\n";
    
    uint64_t base_sinogram = 0x40000000;
    uint64_t base_volume = 0x50000000;
    
    int sample_rate = (width * height > 10000) ? 5 : 1;
    int total_ops = 0;
    int max_ops = 50000;
    
    std::cout << "Using sample rate: 1/" << sample_rate << " for speed\n";
    
    for (int slice = 0; slice < slices && total_ops < max_ops; slice++) {
        std::cout << "  Slice " << slice << "/" << slices << " (" 
                  << (slice * 100 / slices) << "%)...\r" << std::flush;
        
        for (int angle = 0; angle < 180; angle += sample_rate) {
            uint64_t sino_addr = base_sinogram + angle * width * 2;
            engine.on_memory_access(sino_addr, 0, 2);
            
            for (int ray = 0; ray < width; ray += sample_rate) {
                if (total_ops++ >= max_ops) goto ct_done;
                
                uint64_t pixel_addr = sino_addr + ray * 2;
                engine.on_memory_access(pixel_addr, 5, 2);
                
                for (int step = 0; step < 100; step += 20) {
                    int x = static_cast<int>(ray + step * std::cos(angle * 3.14159 / 180.0));
                    int y = static_cast<int>(step * std::sin(angle * 3.14159 / 180.0));
                    
                    if (x >= 0 && x < width && y >= 0 && y < height) {
                        uint64_t voxel_addr = base_volume + slice * width * height * 4 + 
                                             y * width * 4 + x * 4;
                        engine.on_memory_access(voxel_addr, 3, 4);
                    }
                }
            }
        }
    }
    
ct_done:
    std::cout << "\n  Total operations sampled: " << total_ops << "\n";
}

// ========================
// 9. MRI FFT Reconstruction (OPTIMIZED)
// ========================

void simulate_mri_reconstruction(DiscoverEngine& engine, int slices = 50, int width = 256, int height = 256) {
    std::cout << "Simulating MRI Reconstruction: " << slices << " slices, " 
              << width << "x" << height << " k-space...\n";
    
    uint64_t base_kspace = 0x60000000;
    uint64_t base_image = 0x70000000;
    
    int sample_rate = (width * height > 10000) ? 10 : 1;
    std::cout << "Using sample rate: 1/" << sample_rate << " for speed\n";
    
    int total_ops = 0;
    int max_ops = 50000;
    
    for (int slice = 0; slice < slices && total_ops < max_ops; slice++) {
        std::cout << "  Slice " << slice << "/" << slices << " (" 
                  << (slice * 100 / slices) << "%)...\r" << std::flush;
        
        // Row FFTs - sampled
        for (int row = 0; row < height; row += sample_rate) {
            int N = width;
            for (int stage = 1; stage <= 8; stage++) {
                int stride = 1 << stage;
                
                for (int k = 0; k < N; k += stride * sample_rate) {
                    if (total_ops++ >= max_ops) goto mri_done;
                    
                    uint64_t addr1 = base_kspace + slice * width * height * 8 + 
                                    row * width * 8 + k * 8;
                    uint64_t addr2 = addr1 + (stride / 2) * 8;
                    
                    engine.on_memory_access(addr1, 10, 8);
                    engine.on_memory_access(addr2, 10, 8);
                    engine.on_memory_access(addr1, 5, 8);
                    engine.on_memory_access(addr2, 5, 8);
                }
            }
        }
        
        // Column FFTs - heavily sampled (slow part!)
        for (int col = 0; col < width; col += sample_rate * 2) {
            int N = height;
            for (int stage = 1; stage <= 8; stage++) {
                int stride = 1 << stage;
                
                for (int k = 0; k < N; k += stride * sample_rate * 2) {
                    if (total_ops++ >= max_ops) goto mri_done;
                    
                    uint64_t addr1 = base_kspace + slice * width * height * 8 + 
                                    k * width * 8 + col * 8;
                    uint64_t addr2 = addr1 + (stride / 2) * width * 8;
                    
                    engine.on_memory_access(addr1, 10, 8);
                    engine.on_memory_access(addr2, 10, 8);
                    engine.on_memory_access(addr1, 5, 8);
                    engine.on_memory_access(addr2, 5, 8);
                }
            }
        }
        
        // Magnitude calculation - sampled
        for (int i = 0; i < width * height; i += sample_rate * 4) {
            if (total_ops++ >= max_ops) goto mri_done;
            
            uint64_t kspace_addr = base_kspace + slice * width * height * 8 + i * 8;
            uint64_t image_addr = base_image + slice * width * height * 4 + i * 4;
            
            engine.on_memory_access(kspace_addr, 8, 8);
            engine.on_memory_access(image_addr, 2, 4);
        }
    }
    
mri_done:
    std::cout << "\n  Total operations sampled: " << total_ops << "\n";
}
// ========================
// 10. Compressed Sensing MRI (OPTIMIZED)
// ========================

void simulate_mri_compressed_sensing(DiscoverEngine& engine, int slices = 30, int width = 256, int height = 256) {
    std::cout << "Simulating Compressed Sensing MRI: " << slices << " slices...\n";
    
    uint64_t base_measurements = 0x80000000;
    uint64_t base_reconstruction = 0x90000000;
    
    int total_pixels = width * height;
    int sampled_pixels = total_pixels * 3 / 10;
    
    int sample_rate = (total_pixels > 10000) ? 10 : 1;
    std::cout << "Using sample rate: 1/" << sample_rate << " for speed\n";
    
    int total_ops = 0;
    int max_ops = 50000;
    
    for (int slice = 0; slice < slices && total_ops < max_ops; slice++) {
        std::cout << "  Slice " << slice << "/" << slices << " (" 
                  << (slice * 100 / slices) << "%)...\r" << std::flush;
        
        for (int iter = 0; iter < 10; iter++) {
            // Sample sparse measurements
            for (int s = 0; s < sampled_pixels; s += sample_rate) {
                if (total_ops++ >= max_ops) goto cs_done;
                
                int random_idx = (s * 7919) % total_pixels;
                uint64_t meas_addr = base_measurements + slice * total_pixels * 8 + random_idx * 8;
                engine.on_memory_access(meas_addr, 0, 8);
            }
            
            // Sample gradients
            for (int i = 0; i < 100; i += sample_rate) {
                if (total_ops++ >= max_ops) goto cs_done;
                
                int random_idx = (i * 6661) % total_pixels;
                uint64_t recon_addr = base_reconstruction + slice * total_pixels * 4 + random_idx * 4;
                engine.on_memory_access(recon_addr, 20, 4);
            }
            
            // Sample updates
            for (int i = 0; i < total_pixels; i += 10 * sample_rate) {
                if (total_ops++ >= max_ops) goto cs_done;
                
                uint64_t addr = base_reconstruction + slice * total_pixels * 4 + i * 4;
                engine.on_memory_access(addr, 15, 4);
            }
        }
    }
    
cs_done:
    std::cout << "\n  Total operations sampled: " << total_ops << "\n";
}

// ========================
// 11. MAIN: Run Complete Analysis
// ========================

int main() {
    std::cout << "======================================\n";
    std::cout << "DISCOVER STAGE - COMPLETE ANALYSIS\n";
    std::cout << "======================================\n";
    
    std::cout << "\nSelect workload to analyze:\n";
    std::cout << "1. DNA Smith-Waterman Alignment\n";
    std::cout << "2. CT Scan Reconstruction\n";
    std::cout << "3. MRI FFT Reconstruction\n";
    std::cout << "4. Compressed Sensing MRI\n";
    std::cout << "5. Compare All\n";
    std::cout << "Enter choice (1-5): ";
    
    int choice;
    std::cin >> choice;
    
    if (choice == 5) {
        // Compare all workloads
        std::vector<std::pair<std::string, DataProfile>> results;
        
        std::cout << "\n=== Analyzing DNA Smith-Waterman ===\n";
        DiscoverEngine engine1;
        simulate_smith_waterman(engine1, 100, 100);
        results.push_back({"DNA Smith-Waterman", engine1.finalize()});
        
        std::cout << "\n=== Analyzing CT Reconstruction ===\n";
        DiscoverEngine engine2;
        simulate_ct_scan_reconstruction(engine2, 10, 128, 128);
        results.push_back({"CT Reconstruction", engine2.finalize()});
        
        std::cout << "\n=== Analyzing MRI FFT ===\n";
        DiscoverEngine engine3;
        simulate_mri_reconstruction(engine3, 10, 128, 128);
        results.push_back({"MRI FFT", engine3.finalize()});
        
        std::cout << "\n=== Analyzing Compressed Sensing MRI ===\n";
        DiscoverEngine engine4;
        simulate_mri_compressed_sensing(engine4, 10, 128, 128);
        results.push_back({"Compressed Sensing MRI", engine4.finalize()});
        
        // Comparison table
        std::cout << "\n======================================\n";
        std::cout << "WORKLOAD COMPARISON\n";
        std::cout << "======================================\n\n";
        std::cout << "Workload                | Pattern     | Spatial | Temporal | AI     | Memory-Bound | Priority\n";
        std::cout << "------------------------|-------------|---------|----------|--------|--------------|----------\n";
        
        for (const auto& [name, profile] : results) {
            printf("%-23s | %-11s | %6.2f  | %7.2f  | %5.2f  | %-12s | %7.2f\n",
                   name.c_str(),
                   pattern_to_string(profile.pattern),
                   profile.spatial_locality,
                   profile.temporal_locality,
                   profile.arithmetic_intensity,
                   profile.memory_bound ? "YES" : "NO",
                   profile.priority_score);
        }
        
        std::cout << "\n=== Key Insights ===\n";
        std::cout << "DNA: Sequential, memory-bound, excellent for cache blocking\n";
        std::cout << "CT: Mixed pattern, moderate AI, benefits from data layout optimization\n";
        std::cout << "MRI FFT: Strided, compute-bound, needs cache-aware FFT (transpose)\n";
        std::cout << "Compressed Sensing: Random/sparse, high AI, poor locality\n";
        
    } else {
        DiscoverEngine engine;
        
        switch (choice) {
            case 1:
                simulate_smith_waterman(engine, 100, 100);
                break;
            case 2:
                simulate_ct_scan_reconstruction(engine, 10, 128, 128);
                break;
            case 3:
                simulate_mri_reconstruction(engine, 10, 128, 128);
                break;
            case 4:
                simulate_mri_compressed_sensing(engine, 10, 128, 128);
                break;
            default:
                std::cout << "Invalid choice!\n";
                return 1;
        }
        
        DataProfile profile = engine.finalize();
        
        std::cout << "\n=== DATA PROFILE RESULTS ===\n";
        std::cout << "Pattern: " << pattern_to_string(profile.pattern) << "\n";
        std::cout << "Spatial Locality: " << profile.spatial_locality << "\n";
        std::cout << "Mean Reuse Distance: " << profile.mean_reuse_distance << " lines\n";
        std::cout << "Temporal Locality: " << profile.temporal_locality << "\n";
        std::cout << "Optimal Cache Level: " << profile.optimal_cache_level_bytes / 1024 << " KB\n";
        std::cout << "Miss Rate (L1): " << profile.miss_rate_l1 * 100 << "%\n";
        std::cout << "Miss Rate (L2): " << profile.miss_rate_l2 * 100 << "%\n";
        std::cout << "Miss Rate (L3): " << profile.miss_rate_l3 * 100 << "%\n";
        std::cout << "\nArithmetic Intensity: " << profile.arithmetic_intensity << " FLOPS/byte\n";
        std::cout << "Memory-Bound: " << (profile.memory_bound ? "YES" : "NO") << "\n";
        std::cout << "Effective Memory Level: " << profile.effective_memory_level << "\n";
        std::cout << "Attainable Performance: " << profile.attainable_perf_gflops << " GFLOPS\n";
        std::cout << "\nEntropy: " << profile.entropy << " bits\n";
        std::cout << "Is Sparse: " << (profile.is_sparse_data ? "YES" : "NO") << "\n";
        std::cout << "Is DNA: " << (profile.is_dna_data ? "YES" : "NO") << "\n";
        std::cout << "\n*** PRIORITY SCORE: " << profile.priority_score << " ***\n";
        
        engine.print_statistics();
        
        std::cout << "\n=== OPTIMIZATION RECOMMENDATIONS ===\n";
        if (profile.memory_bound) {
            std::cout << "✓ MEMORY-BOUND: Focus on reducing data movement\n";
            std::cout << "  - Apply data compression/encoding\n";
            std::cout << "  - Improve cache blocking/tiling\n";
            std::cout << "  - Reduce precision where possible\n";
        } else {
            std::cout << "✓ COMPUTE-BOUND: Focus on computation optimization\n";
            std::cout << "  - Vectorization (SIMD)\n";
            std::cout << "  - Reduce redundant operations\n";
        }
        
        if (profile.spatial_locality > 0.8f) {
            std::cout << "✓ Excellent spatial locality - prefetching effective\n";
        } else if (profile.spatial_locality < 0.3f) {
            std::cout << "✗ Poor spatial locality - consider data structure transformation\n";
        }
        
        if (profile.temporal_locality > 0.5f) {
            std::cout << "✓ Good temporal locality - keep in " 
                     << profile.effective_memory_level << " cache\n";
        } else {
            std::cout << "✗ Poor temporal locality - consider streaming optimizations\n";
        }
        
        if (profile.pattern == AccessPattern::STRIDED) {
            std::cout << "→ STRIDED access detected - consider loop tiling/blocking\n";
        } else if (profile.pattern == AccessPattern::RANDOM) {
            std::cout << "→ RANDOM access detected - consider:\n";
            std::cout << "  - Data structure reorganization (Cuthill-McKee)\n";
            std::cout << "  - Software prefetching\n";
            std::cout << "  - Cache-oblivious algorithms\n";
        } else if (profile.pattern == AccessPattern::POINTER_CHASE) {
            std::cout << "→ POINTER-CHASE detected - consider:\n";
            std::cout << "  - Array-of-structs to struct-of-arrays\n";
            std::cout << "  - Node reordering (spatial locality)\n";
            std::cout << "  - Prefetch next pointers\n";
        }
    }
    
    std::cout << "\n======================================\n";
    std::cout << "Analysis complete!\n";
    std::cout << "======================================\n";
    
    return 0;
}