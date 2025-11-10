"""
Adaptive Data-Aware Runtime System
Implementation based on Technical Specification (Nov 2, 2025)
"""

import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict
import time


# ============================================================================
# Stage 1: DISCOVER - Data Discovery and Profiling
# ============================================================================

class DataTypePattern(Enum):
    """Data type classification from Section 3.1.1"""
    SYMBOLIC = "symbolic"
    NUMERIC = "numeric"
    SPARSE = "sparse"
    POINTER_CHAIN = "pointer_chain"
    HASH_TABLE = "hash_table"
    MIXED = "mixed"


class AccessPattern(Enum):
    """Access pattern classification from Section 3.1.2"""
    SEQUENTIAL = "sequential"
    STRIDED = "strided"
    RANDOM = "random"
    POINTER_CHASE = "pointer_chase"


@dataclass
class DataProfile:
    """Complete data profile from discovery stage"""
    data_type: DataTypePattern
    access_pattern: AccessPattern
    spatial_locality: float
    reuse_distance: float
    arithmetic_intensity: float
    value_range: Tuple[float, float]
    sparsity: float
    size_bytes: int


class DiscoveryEngine:
    """Stage 1: Discover - Section 3.1"""
    
    SAMPLE_SIZE = 1024
    CACHE_LINE_SIZE = 64
    
    @staticmethod
    def classify_data_type(data: np.ndarray) -> DataTypePattern:
        """Section 3.1.1: Data Type Classification"""
        if data.dtype.kind in ['U', 'S', 'O']:  # String types
            # Sample for symbolic detection
            sample = data.flat[:min(len(data.flat), DiscoveryEngine.SAMPLE_SIZE)]
            
            # DNA detection (Eq. 3)
            dna_bases = set('AGTCN')
            if isinstance(sample[0], (str, bytes)):
                flat_str = ''.join(str(s).upper() for s in sample)
                dna_freq = sum(c in dna_bases for c in flat_str) / max(len(flat_str), 1)
                if dna_freq > 0.8:
                    return DataTypePattern.SYMBOLIC
            
            # Protein detection (Eq. 4)
            amino_acids = set('ACDEFGHIKLMNPQRSTVWY')
            if isinstance(sample[0], (str, bytes)):
                flat_str = ''.join(str(s).upper() for s in sample)
                protein_freq = sum(c in amino_acids for c in flat_str) / max(len(flat_str), 1)
                if protein_freq > 0.8:
                    return DataTypePattern.SYMBOLIC
        
        # Sparsity detection (Eq. 5-6)
        sample = data.flat[:min(len(data.flat), DiscoveryEngine.SAMPLE_SIZE)]
        sparsity = np.count_nonzero(sample == 0) / len(sample)
        if sparsity > 0.5:
            return DataTypePattern.SPARSE
        
        return DataTypePattern.NUMERIC
    
    @staticmethod
    def analyze_access_pattern(address_trace: List[int]) -> Tuple[AccessPattern, float]:
        """Section 3.1.2: Access Pattern Analysis"""
        if len(address_trace) < 2:
            return AccessPattern.SEQUENTIAL, 1.0
        
        # Compute strides (Eq. 7)
        strides = [address_trace[i+1] - address_trace[i] 
                   for i in range(len(address_trace) - 1)]
        
        if not strides:
            return AccessPattern.SEQUENTIAL, 1.0
        
        stride_variance = np.var(strides)
        first_stride = strides[0]
        
        # Classification rules (Eq. 8-10)
        if stride_variance < 1e-6:  # All strides equal
            if abs(first_stride) < DiscoveryEngine.CACHE_LINE_SIZE:
                # Sequential (Eq. 8)
                return AccessPattern.SEQUENTIAL, 1.0
            else:
                # Strided (Eq. 9)
                spatial_locality = max(0.5, 0.9 - abs(first_stride) / 1000)
                return AccessPattern.STRIDED, spatial_locality
        
        # Random (Eq. 10)
        if stride_variance > 1000:
            return AccessPattern.RANDOM, 0.2
        
        return AccessPattern.RANDOM, 0.3
    
    @staticmethod
    def compute_reuse_distance(address_trace: List[int]) -> float:
        """Section 3.1.3: Reuse Distance Calculation (Algorithm 1)"""
        last_access = {}
        distances = []
        
        for i, addr in enumerate(address_trace):
            cache_line = (addr // 64) * 64
            
            if cache_line in last_access:
                distances.append(i - last_access[cache_line])
            
            last_access[cache_line] = i
        
        return np.mean(distances) if distances else float('inf')
    
    @staticmethod
    def compute_arithmetic_intensity(flops: int, bytes_accessed: int) -> float:
        """Section 3.1.4: Arithmetic Intensity (Eq. 12-15)"""
        if bytes_accessed == 0:
            return 0.0
        return flops / bytes_accessed
    
    def profile(self, data: np.ndarray, 
                address_trace: Optional[List[int]] = None,
                flops: int = 0,
                bytes_accessed: Optional[int] = None) -> DataProfile:
        """Complete data profiling"""
        
        # Data type classification
        data_type = self.classify_data_type(data)
        
        # Access pattern analysis
        if address_trace:
            access_pattern, spatial_locality = self.analyze_access_pattern(address_trace)
            reuse_distance = self.compute_reuse_distance(address_trace)
        else:
            access_pattern = AccessPattern.SEQUENTIAL
            spatial_locality = 1.0
            reuse_distance = 1.0
        
        # Arithmetic intensity
        if bytes_accessed is None:
            bytes_accessed = data.nbytes
        arithmetic_intensity = self.compute_arithmetic_intensity(flops, bytes_accessed)
        
        # Value range and sparsity
        if data.dtype.kind in ['i', 'u', 'f']:
            value_range = (float(np.min(data)), float(np.max(data)))
            sparsity = np.count_nonzero(data == 0) / data.size
        else:
            value_range = (0.0, 0.0)
            sparsity = 0.0
        
        return DataProfile(
            data_type=data_type,
            access_pattern=access_pattern,
            spatial_locality=spatial_locality,
            reuse_distance=reuse_distance,
            arithmetic_intensity=arithmetic_intensity,
            value_range=value_range,
            sparsity=sparsity,
            size_bytes=data.nbytes
        )


# ============================================================================
# Stage 2: TRANSFORM - Precision and Format Optimization
# ============================================================================

class DataFormat(Enum):
    """Optimal precision formats from Table 2"""
    INT8 = "int8"
    INT16 = "int16"
    UINT32 = "uint32"
    FP16 = "float16"
    BFLOAT16 = "bfloat16"
    FP32 = "float32"
    DNA_2BIT = "dna_2bit"


class TransformationEngine:
    """Stage 2: Transform - Section 3.2"""
    
    # DNA encoding table (Section 3.2.1, Table 1)
    DNA_ENCODING = {
        'A': 0b00, 'a': 0b00,
        'G': 0b01, 'g': 0b01,
        'T': 0b10, 't': 0b10,
        'C': 0b11, 'c': 0b11,
        'N': 0b00, 'n': 0b00  # Ambiguous
    }
    
    @staticmethod
    def encode_dna_2bit(sequence: str) -> np.ndarray:
        """Section 3.2.1: DNA 2-bit encoding (4x compression)"""
        bases_per_int = 32  # 32 bases per 64-bit integer
        num_ints = (len(sequence) + bases_per_int - 1) // bases_per_int
        encoded = np.zeros(num_ints, dtype=np.uint64)
        
        for i, base in enumerate(sequence):
            int_idx = i // bases_per_int
            bit_pos = (i % bases_per_int) * 2
            encoded[int_idx] |= (TransformationEngine.DNA_ENCODING.get(base, 0) << bit_pos)
        
        return encoded
    
    @staticmethod
    def select_optimal_format(profile: DataProfile, error_tolerance: float = 0.01) -> DataFormat:
        """Section 3.2.2: Optimal Precision Selection (Algorithm 2)"""
        min_val, max_val = profile.value_range
        value_range = max_val - min_val
        
        # Algorithm 2 implementation
        if value_range < 256 and error_tolerance > 0.1:
            return DataFormat.INT8
        elif value_range < 65536 and error_tolerance > 0.01:
            return DataFormat.INT16
        elif abs(max_val) < 65504 and error_tolerance > 0.001:
            return DataFormat.FP16
        elif error_tolerance > 0.01:
            return DataFormat.BFLOAT16
        else:
            return DataFormat.FP32
    
    @staticmethod
    def compute_effective_dimensionality(dims: int, sparsity: float, correlation: float) -> int:
        """Section 3.2.3: Effective Dimensionality Reduction (Eq. 18)"""
        d_eff = dims * (1 - sparsity) * (1 - correlation)
        return int(d_eff)
    
    @staticmethod
    def johnson_lindenstrauss_bound(n_points: int, distortion: float = 0.1) -> int:
        """Section 3.2.3: JL Random Projection (Eq. 19-20)"""
        epsilon = distortion
        k = 4 * np.log(n_points) / (epsilon**2 / 2 - epsilon**3 / 3)
        return int(np.ceil(k))
    
    def transform(self, data: np.ndarray, profile: DataProfile, 
                  target_format: Optional[DataFormat] = None) -> np.ndarray:
        """Apply optimal transformation"""
        
        if profile.data_type == DataTypePattern.SYMBOLIC and data.dtype.kind in ['U', 'S']:
            # DNA encoding
            if len(data.shape) == 1:
                sequence = ''.join(str(x) for x in data)
                return self.encode_dna_2bit(sequence)
        
        # Numeric precision optimization
        if target_format is None:
            target_format = self.select_optimal_format(profile)
        
        format_map = {
            DataFormat.INT8: np.int8,
            DataFormat.INT16: np.int16,
            DataFormat.UINT32: np.uint32,
            DataFormat.FP16: np.float16,
            DataFormat.FP32: np.float32,
        }
        
        if target_format in format_map:
            return data.astype(format_map[target_format])
        
        return data


# ============================================================================
# Stage 3: ROUTE - Memory Hierarchy Management
# ============================================================================

@dataclass
class MemoryLevel:
    """Memory hierarchy parameters (Table 3)"""
    name: str
    size: int  # bytes
    latency: int  # cycles
    bandwidth: float  # GB/s


class RoutingEngine:
    """Stage 3: Route - Section 3.3"""
    
    # Default memory hierarchy (Table 3)
    MEMORY_HIERARCHY = [
        MemoryLevel("L1", 32 * 1024, 4, 1000.0),
        MemoryLevel("L2", 256 * 1024, 12, 500.0),
        MemoryLevel("L3", 8 * 1024 * 1024, 40, 200.0),
        MemoryLevel("RAM", 16 * 1024 * 1024 * 1024, 200, 50.0),
    ]
    
    @staticmethod
    def compute_movement_cost(data_size: int, src: MemoryLevel, 
                             dst: MemoryLevel) -> float:
        """Section 3.3.2: Data Movement Cost (Eq. 21-22)"""
        latency_diff = abs(dst.latency - src.latency)
        transfer_time = data_size / (dst.bandwidth * 1e9)  # Convert GB/s to bytes/s
        return latency_diff + transfer_time
    
    @staticmethod
    def compute_temporal_benefit(reuse_distance: float, cache_capacity: int) -> float:
        """Section 3.3.3: Temporal Locality Benefit (Eq. 23)"""
        return np.exp(-reuse_distance / cache_capacity)
    
    @staticmethod
    def compute_optimal_tile_size(cache_size: int, num_arrays: int, 
                                 element_size: int) -> int:
        """Section 3.3.4: Optimal Tile Size for cache blocking"""
        B_squared = cache_size / (num_arrays * element_size)
        B = int(np.sqrt(B_squared))
        return max(1, B)
    
    def select_memory_level(self, profile: DataProfile) -> MemoryLevel:
        """Select optimal memory level based on data profile"""
        
        # Fit in smallest cache level that can hold the data
        for level in self.MEMORY_HIERARCHY:
            benefit = self.compute_temporal_benefit(profile.reuse_distance, level.size)
            
            if profile.size_bytes <= level.size and benefit > 0.5:
                return level
        
        return self.MEMORY_HIERARCHY[-1]  # RAM


# ============================================================================
# Stage 4: OPTIMIZE - Irregular Access Pattern Optimization
# ============================================================================

class OptimizationEngine:
    """Stage 4: Optimize - Section 4"""
    
    @staticmethod
    def optimize_pointer_chase(chain_length: int, memory_latency: int = 200) -> Dict[str, Any]:
        """Section 4.1: Pointer-Chase Optimization"""
        base_cost = chain_length * memory_latency
        
        # Prefetching strategy
        prefetch_benefit = 0.3  # 30% reduction with software prefetching
        optimized_cost = base_cost * (1 - prefetch_benefit)
        
        return {
            'base_cost': base_cost,
            'optimized_cost': optimized_cost,
            'speedup': base_cost / optimized_cost,
            'strategy': 'software_prefetch'
        }
    
    @staticmethod
    def optimize_sparse_data(sparsity: float, data_size: int) -> Dict[str, Any]:
        """Section 4.2: Sparse Data Optimization"""
        # Use compressed sparse format
        compression_ratio = 1 - sparsity
        compressed_size = int(data_size * compression_ratio)
        
        return {
            'original_size': data_size,
            'compressed_size': compressed_size,
            'memory_saved': data_size - compressed_size,
            'format': 'CSR' if sparsity > 0.5 else 'dense'
        }


# ============================================================================
# Complete Runtime System
# ============================================================================

class AdaptiveRuntime:
    """Complete four-stage adaptive runtime system"""
    
    def __init__(self):
        self.discovery = DiscoveryEngine()
        self.transformation = TransformationEngine()
        self.routing = RoutingEngine()
        self.optimization = OptimizationEngine()
        self.profiles = {}
    
    def analyze_and_optimize(self, data: np.ndarray, 
                            name: str = "data",
                            address_trace: Optional[List[int]] = None,
                            flops: int = 0) -> Dict[str, Any]:
        """Complete analysis and optimization pipeline"""
        
        start_time = time.time()
        
        # Stage 1: Discover
        profile = self.discovery.profile(data, address_trace, flops)
        self.profiles[name] = profile
        
        # Stage 2: Transform
        optimal_format = self.transformation.select_optimal_format(profile)
        transformed_data = self.transformation.transform(data, profile, optimal_format)
        
        # Stage 3: Route
        memory_level = self.routing.select_memory_level(profile)
        tile_size = self.routing.compute_optimal_tile_size(
            memory_level.size, 1, transformed_data.itemsize
        )
        
        # Stage 4: Optimize
        optimization_result = {}
        if profile.access_pattern == AccessPattern.POINTER_CHASE:
            optimization_result = self.optimization.optimize_pointer_chase(100)
        elif profile.sparsity > 0.5:
            optimization_result = self.optimization.optimize_sparse_data(
                profile.sparsity, profile.size_bytes
            )
        
        analysis_time = time.time() - start_time
        
        return {
            'profile': profile,
            'original_size': data.nbytes,
            'optimized_size': transformed_data.nbytes,
            'memory_reduction': data.nbytes / transformed_data.nbytes if transformed_data.nbytes > 0 else 1.0,
            'optimal_format': optimal_format,
            'memory_level': memory_level.name,
            'tile_size': tile_size,
            'optimization': optimization_result,
            'analysis_time_ms': analysis_time * 1000,
            'transformed_data': transformed_data
        }
    
    def print_analysis(self, result: Dict[str, Any]):
        """Print detailed analysis results"""
        print("\n" + "="*70)
        print("ADAPTIVE RUNTIME ANALYSIS")
        print("="*70)
        
        profile = result['profile']
        print(f"\n[DISCOVER] Data Profile:")
        print(f"  Data Type:          {profile.data_type.value}")
        print(f"  Access Pattern:     {profile.access_pattern.value}")
        print(f"  Spatial Locality:   {profile.spatial_locality:.3f}")
        print(f"  Reuse Distance:     {profile.reuse_distance:.1f}")
        print(f"  Arithmetic Intensity: {profile.arithmetic_intensity:.3f}")
        print(f"  Sparsity:           {profile.sparsity:.2%}")
        
        print(f"\n[TRANSFORM] Optimization:")
        print(f"  Original Size:      {result['original_size']:,} bytes")
        print(f"  Optimized Size:     {result['optimized_size']:,} bytes")
        print(f"  Memory Reduction:   {result['memory_reduction']:.2f}x")
        print(f"  Optimal Format:     {result['optimal_format'].value}")
        
        print(f"\n[ROUTE] Memory Placement:")
        print(f"  Target Level:       {result['memory_level']}")
        print(f"  Tile Size:          {result['tile_size']}")
        
        if result['optimization']:
            print(f"\n[OPTIMIZE] Pattern Optimization:")
            for key, value in result['optimization'].items():
                print(f"  {key:20s}: {value}")
        
        print(f"\n[RUNTIME] Analysis Time: {result['analysis_time_ms']:.2f} ms")
        print("="*70 + "\n")


# Example usage
if __name__ == "__main__":
    # Example 1: DNA sequence data
    print("Example 1: DNA Sequence Analysis")
    dna_sequence = np.array(list("AGCTTAGCTAGCTAGCTACGATCGATCGTAGCTAGC" * 100))
    
    runtime = AdaptiveRuntime()
    result = runtime.analyze_and_optimize(dna_sequence, "dna_seq")
    runtime.print_analysis(result)
    
    # Example 2: Sparse matrix
    print("\nExample 2: Sparse Matrix Analysis")
    sparse_matrix = np.random.rand(1000, 1000)
    sparse_matrix[sparse_matrix < 0.8] = 0  # 80% sparse
    
    result = runtime.analyze_and_optimize(sparse_matrix, "sparse_matrix")
    runtime.print_analysis(result)
