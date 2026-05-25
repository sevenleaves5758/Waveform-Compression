import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit import pulse
from qiskit import transpile
from qiskit.compiler import schedule
from qiskit.providers import Backend
from qiskit import assemble
from qiskit import qasm2
from qiskit.pulse import Schedule, Play, Waveform
from qiskit_aer import Aer
from qiskit_aer import AerSimulator
import time
import argparse
import sys
import os
import psutil
import gc
import zlib
import pickle
import qiskit
print(qiskit.__version__)
import qiskit.providers.fake_provider as fp
print([attr for attr in dir(fp) if 'Fake' in attr])
import matplotlib.pyplot as plt
from qiskit.providers.fake_provider import Fake127QPulseV1

# ============================================================================
# [NEW] 实验重复次数
# ============================================================================
NUM_REPEATS = 5

# ============================================================================
# [NEW] openpyxl 导入 (用于 Excel 输出)
# ============================================================================
try:
    import openpyxl
    from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
    from openpyxl.utils import get_column_letter
    OPENPYXL_AVAILABLE = True
    print("openpyxl library loaded successfully.")
except ImportError:
    OPENPYXL_AVAILABLE = False
    print("openpyxl library not available. Will export to CSV instead.")
    print("Install with: pip install openpyxl")

# ============================================================================
# [NEW] LZ4 支持 - 三级回退: Python包 -> ctypes系统库 -> 禁用
# ============================================================================
LZ4_AVAILABLE = False
lz4_frame = None
_LZ4_CTYPES_WRAPPER = None

# 级别1: 尝试导入 Python lz4 包
try:
    import lz4.frame as _lz4_frame
    lz4_frame = _lz4_frame
    LZ4_AVAILABLE = True
    print("LZ4 library loaded successfully (Python package).")
except ImportError:
    print("LZ4 Python package not available. Trying ctypes fallback...")

    # 级别2: 尝试通过 ctypes 调用系统 liblz4.so
    try:
        import ctypes
        import ctypes.util

        class LZ4CTypesWrapper:
            """通过 ctypes 调用系统 liblz4 共享库, 模拟 lz4.frame 接口"""

            def __init__(self):
                self.lib = None
                self._load_library()

            def _load_library(self):
                search_paths = []
                lib_path = ctypes.util.find_library('lz4')
                if lib_path:
                    search_paths.append(lib_path)
                for prefix in ['/usr/lib/x86_64-linux-gnu/', '/usr/lib/aarch64-linux-gnu/',
                               '/usr/lib64/', '/usr/lib/', '/usr/local/lib/']:
                    for name in ['liblz4.so.1.9.4', 'liblz4.so.1', 'liblz4.so']:
                        search_paths.append(os.path.join(prefix, name))
                for path in search_paths:
                    try:
                        self.lib = ctypes.CDLL(path)
                        if hasattr(self.lib, 'LZ4F_compressFrame') and hasattr(self.lib, 'LZ4F_decompress'):
                            self._setup_signatures()
                            return
                        else:
                            self.lib = None
                    except OSError:
                        continue
                raise ImportError("Could not find liblz4 shared library on the system")

            def _setup_signatures(self):
                self.lib.LZ4F_compressFrameBound.restype = ctypes.c_size_t
                self.lib.LZ4F_compressFrameBound.argtypes = [ctypes.c_size_t, ctypes.c_void_p]
                self.lib.LZ4F_compressFrame.restype = ctypes.c_size_t
                self.lib.LZ4F_compressFrame.argtypes = [
                    ctypes.c_void_p, ctypes.c_size_t,
                    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                ]
                self.lib.LZ4F_createDecompressionContext.restype = ctypes.c_int
                self.lib.LZ4F_createDecompressionContext.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint,
                ]
                self.lib.LZ4F_freeDecompressionContext.restype = ctypes.c_int
                self.lib.LZ4F_freeDecompressionContext.argtypes = [ctypes.c_void_p]
                self.lib.LZ4F_decompress.restype = ctypes.c_size_t
                self.lib.LZ4F_decompress.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p,
                ]

            def compress(self, data, compression_level=0):
                if isinstance(data, (bytearray, memoryview)):
                    data = bytes(data)
                src_size = len(data)
                bound = self.lib.LZ4F_compressFrameBound(src_size, None)
                dst_buf = ctypes.create_string_buffer(bound)
                compressed_size = self.lib.LZ4F_compressFrame(
                    dst_buf, bound, data, src_size, None)
                return dst_buf.raw[:compressed_size]

            def decompress(self, data):
                if isinstance(data, (bytearray, memoryview)):
                    data = bytes(data)
                compressed_size = len(data)
                dctx = ctypes.c_void_p()
                err = self.lib.LZ4F_createDecompressionContext(ctypes.byref(dctx), 1)
                if err != 0:
                    raise RuntimeError(f"LZ4F_createDecompressionContext failed: {err}")
                try:
                    result_parts = []
                    src_offset = 0
                    dst_chunk_size = 65536
                    while src_offset < compressed_size:
                        remaining_src = compressed_size - src_offset
                        dst_buf = ctypes.create_string_buffer(dst_chunk_size)
                        dst_size = ctypes.c_size_t(dst_chunk_size)
                        src_size_ptr = ctypes.c_size_t(remaining_src)
                        src_data = data[src_offset:src_offset + remaining_src]
                        ret = self.lib.LZ4F_decompress(
                            dctx, dst_buf, ctypes.byref(dst_size),
                            src_data, ctypes.byref(src_size_ptr), None)
                        if dst_size.value > 0:
                            result_parts.append(dst_buf.raw[:dst_size.value])
                        src_offset += src_size_ptr.value
                        if ret == 0:
                            break
                    return b''.join(result_parts)
                finally:
                    self.lib.LZ4F_freeDecompressionContext(dctx)

        _LZ4_CTYPES_WRAPPER = LZ4CTypesWrapper()
        lz4_frame = _LZ4_CTYPES_WRAPPER
        LZ4_AVAILABLE = True
        print("LZ4 library loaded successfully (ctypes fallback via system liblz4.so).")
    except Exception as e:
        LZ4_AVAILABLE = False
        lz4_frame = None
        print(f"LZ4 ctypes fallback also failed: {e}")
        print("LZ4 compression will be disabled.")
        print("Install Python package with: pip install lz4")

# ============================================================================
# [MODIFIED] 量化函数 - 将波形量化到指定位深度，同时返回量化步长
# ============================================================================
def quantize_waveform(samples, bits=12):
    """
    将波形量化到指定位深度
    参数：
        samples: 复数波形数组 (complex128)
        bits: 量化位深度 (默认12位)
    返回：
        quantized_key: 量化后的哈希键（用于字典查找）
        scale: 缩放因子
        max_val: 原始最大值
        quant_step: 量化步长（原始域，用于二级容差匹配）
    """
    real_part = samples.real
    imag_part = samples.imag
    max_val = max(np.max(np.abs(real_part)), np.max(np.abs(imag_part)))
    if max_val == 0:
        max_val = 1.0
    levels = 2 ** bits
    scale = (levels // 2 - 1) / max_val
    quantized_real = np.round(real_part * scale).astype(np.int32)
    quantized_imag = np.round(imag_part * scale).astype(np.int32)
    quant_step = max_val / (levels // 2 - 1)
    quantized_key = (samples.shape, quantized_real.tobytes(), quantized_imag.tobytes())
    return quantized_key, scale, max_val, quant_step

# ============================================================================
# [NEW] 容差匹配函数 - 用于量化后的二级匹配
# ============================================================================
def tolerance_match(pulse_a, pulse_b, tolerance):
    """
    判断两个脉冲是否在容差范围内匹配
    参数：
        pulse_a: 第一个脉冲的复数数组
        pulse_b: 第二个脉冲的复数数组
        tolerance: 最大允许偏差 (原始域)
    返回：
        bool: 是否匹配
        float: 最大绝对偏差
    """
    if len(pulse_a) != len(pulse_b):
        return False, float('inf')
    diff = np.abs(pulse_a - pulse_b)
    max_diff = np.max(diff)
    return max_diff <= tolerance, max_diff

# ============================================================================
# [NEW] MSE 计算函数 - 计算原始波形与重建波形之间的均方误差
# ============================================================================
def compute_mse_between_waveforms(original_pulses, restored_pulses):
    """
    计算原始脉冲字典与重建脉冲字典之间的 MSE 及相关指标
    """
    mse_per_qubit = {}
    max_abs_per_qubit = {}
    total_se = 0.0
    total_samples = 0
    global_max_abs = 0.0
    for qubit in original_pulses:
        orig = original_pulses[qubit]
        if qubit not in restored_pulses:
            se = np.sum(np.abs(orig) ** 2)
            total_se += se
            total_samples += len(orig)
            mse_per_qubit[qubit] = float(np.mean(np.abs(orig) ** 2))
            max_abs_per_qubit[qubit] = float(np.max(np.abs(orig)))
            global_max_abs = max(global_max_abs, np.max(np.abs(orig)))
            continue
        rest = restored_pulses[qubit]
        min_len = min(len(orig), len(rest))
        diff = orig[:min_len] - rest[:min_len]
        se = np.sum(np.abs(diff) ** 2)
        total_se += se
        total_samples += min_len
        if len(orig) > min_len:
            extra_se = np.sum(np.abs(orig[min_len:]) ** 2)
            total_se += extra_se
            total_samples += (len(orig) - min_len)
        elif len(rest) > min_len:
            extra_se = np.sum(np.abs(rest[min_len:]) ** 2)
            total_se += extra_se
            total_samples += (len(rest) - min_len)
        q_mse = float(np.mean(np.abs(diff) ** 2)) if min_len > 0 else 0.0
        q_max_abs = float(np.max(np.abs(diff))) if min_len > 0 else 0.0
        mse_per_qubit[qubit] = q_mse
        max_abs_per_qubit[qubit] = q_max_abs
        global_max_abs = max(global_max_abs, q_max_abs)
    for qubit in restored_pulses:
        if qubit not in original_pulses:
            rest = restored_pulses[qubit]
            extra_se = np.sum(np.abs(rest) ** 2)
            total_se += extra_se
            total_samples += len(rest)
            mse_per_qubit[qubit] = float(np.mean(np.abs(rest) ** 2))
            max_abs_per_qubit[qubit] = float(np.max(np.abs(rest)))
    mse = total_se / total_samples if total_samples > 0 else 0.0
    peak_val = 0.0
    for qubit in original_pulses:
        peak_val = max(peak_val, float(np.max(np.abs(original_pulses[qubit]))))
    if peak_val == 0:
        peak_val = 1.0
    psnr = 10.0 * np.log10(peak_val ** 2 / mse) if mse > 0 else float('inf')
    return {
        'mse': mse,
        'mse_per_qubit': mse_per_qubit,
        'max_abs_error': global_max_abs,
        'max_abs_error_per_qubit': max_abs_per_qubit,
        'psnr': psnr,
        'n_samples': total_samples,
    }

# ============================================================================
# [NEW] 纯量化 MSE 计算函数 - 直接衡量量化本身引入的信号失真
# ============================================================================
def compute_pure_quantization_mse(gate_pulses, bits):
    """
    计算纯量化 MSE: 将波形量化到指定位深度后反量化, 与原始波形对比。
    """
    mse_per_qubit = {}
    max_abs_per_qubit = {}
    total_se = 0.0
    total_samples = 0
    global_max_abs = 0.0
    all_quant_steps = []
    for qubit, samples in gate_pulses.items():
        real_part = samples.real
        imag_part = samples.imag
        max_val = max(np.max(np.abs(real_part)), np.max(np.abs(imag_part)))
        if max_val == 0:
            max_val = 1.0
        levels = 2 ** bits
        scale = (levels // 2 - 1) / max_val
        quant_step = max_val / (levels // 2 - 1)
        all_quant_steps.append(quant_step)
        quantized_real = np.round(real_part * scale).astype(np.int32)
        quantized_imag = np.round(imag_part * scale).astype(np.int32)
        dequant_real = quantized_real.astype(np.float64) / scale
        dequant_imag = quantized_imag.astype(np.float64) / scale
        dequant_samples = dequant_real + 1j * dequant_imag
        diff = samples - dequant_samples
        se = np.sum(np.abs(diff) ** 2)
        n = len(samples)
        total_se += se
        total_samples += n
        mse_per_qubit[qubit] = float(se / n) if n > 0 else 0.0
        q_max_abs = float(np.max(np.abs(diff))) if n > 0 else 0.0
        max_abs_per_qubit[qubit] = q_max_abs
        global_max_abs = max(global_max_abs, q_max_abs)
    mse = total_se / total_samples if total_samples > 0 else 0.0
    peak_val = 0.0
    for qubit in gate_pulses:
        peak_val = max(peak_val, float(np.max(np.abs(gate_pulses[qubit]))))
    if peak_val == 0:
        peak_val = 1.0
    psnr = 10.0 * np.log10(peak_val ** 2 / mse) if mse > 0 else float('inf')
    avg_quant_step = float(np.mean(all_quant_steps)) if all_quant_steps else 0.0
    return {
        'mse': mse,
        'mse_per_qubit': mse_per_qubit,
        'max_abs_error': global_max_abs,
        'max_abs_error_per_qubit': max_abs_per_qubit,
        'psnr': psnr,
        'n_samples': total_samples,
        'avg_quant_step': avg_quant_step,
    }

# ============================================================================
# [MQTbench 集成] 智能路由：直接调用 mqt.bench 或读取预生成的 .qasm 文件
# ============================================================================
MQTBENCH_QASM_DIR = os.path.join(os.getcwd(), "benchmarks_output")

def get_mqtbench_qasm(algorithm_name, num_qubits, level=0):
    print(f"[MQTbench] 切换至文件读取模式...")
    filename = f"{algorithm_name}_{num_qubits}q.qasm"
    filepath = os.path.join(MQTBENCH_QASM_DIR, filename)
    if os.path.exists(filepath):
        print(f"[MQTbench] ✓ 找到预生成文件: {filepath}")
        with open(filepath, 'r', encoding='utf-8') as f:
            qasm_str = f.read()
        print(f"[MQTbench] ✓ 文件读取成功！QASM 共 {len(qasm_str.strip().splitlines())} 行")
        return qasm_str
    else:
        print(f"[MQTbench] ✗ 文件未找到: {filepath}")
        print(f"[MQTbench] 提示: 请先在 bench_env 中运行生成脚本，将 .qasm 文件放入 '{MQTBENCH_QASM_DIR}' 目录。")
        return None

def get_connected_qubits(backend, num_qubits_needed):
    coupling_map = backend.configuration().coupling_map
    print(f"Backend coupling map: {coupling_map}")
    if coupling_map is None:
        print("Warning: Coupling map is None, using default mapping")
        return {i: i for i in range(num_qubits_needed)}
    visited = set()
    for start_qubit in range(backend.configuration().num_qubits):
        if start_qubit in visited:
            continue
        connected_component = []
        queue = [start_qubit]
        while queue and len(connected_component) < num_qubits_needed:
            current = queue.pop(0)
            if current not in connected_component:
                connected_component.append(current)
                visited.add(current)
                for connection in coupling_map:
                    if connection[0] == current and connection[1] not in connected_component:
                        queue.append(connection[1])
                    elif connection[1] == current and connection[0] not in connected_component:
                        queue.append(connection[0])
        if len(connected_component) >= num_qubits_needed:
            mapping = {i: connected_component[i] for i in range(num_qubits_needed)}
            print(f"Found connected qubits: {mapping}")
            return mapping
    default_mapping = {i: i for i in range(min(num_qubits_needed, backend.configuration().num_qubits))}
    print(f"Using default mapping: {default_mapping}")
    return default_mapping

# ============================================================================
# [NEW] Excel 导出函数 - 将实验平均值写入 Excel
# ============================================================================
def export_results_to_excel(sensitivity_avg_results, compression_avg_results,
                            pure_quant_mse, bits_list, tolerance_factors,
                            orig_size_MB, size_zlib_MB, size_lz4_MB,
                            zlib_ratio, lz4_ratio,
                            all_sensitivity_raw_runs=None,
                            all_compression_raw_runs=None,
                            filename="experiment_results_averaged.xlsx"):
    """
    将五次实验的平均值结果写入 Excel 文件。
    包含多个 Sheet:
      - Sensitivity_Avg: 敏感性分析平均值
      - Compression_Avg: 压缩对比平均值
      - PureQuantMSE: 纯量化 MSE
      - Sensitivity_AllRuns: 敏感性分析所有原始数据
      - Compression_AllRuns: 压缩对比所有原始数据
    """
    output_path = os.path.join(os.getcwd(), filename)
    print(f"\n{'=' * 80}")
    print(f"[Excel] 正在导出 {NUM_REPEATS} 次实验平均值到: {output_path}")
    print(f"{'=' * 80}")

    if OPENPYXL_AVAILABLE:
        wb = openpyxl.Workbook()

        # 样式定义
        header_font = Font(bold=True, size=11)
        header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        header_font_white = Font(bold=True, size=11, color="FFFFFF")
        thin_border = Border(
            left=Side(style='thin'), right=Side(style='thin'),
            top=Side(style='thin'), bottom=Side(style='thin')
        )
        center_align = Alignment(horizontal='center', vertical='center')

        def style_header(ws, row, max_col):
            for col in range(1, max_col + 1):
                cell = ws.cell(row=row, column=col)
                cell.font = header_font_white
                cell.fill = header_fill
                cell.border = thin_border
                cell.alignment = center_align

        def style_data(ws, start_row, end_row, max_col):
            for r in range(start_row, end_row + 1):
                for c in range(1, max_col + 1):
                    cell = ws.cell(row=r, column=c)
                    cell.border = thin_border
                    cell.alignment = center_align

        # ========== Sheet 1: Sensitivity_Avg ==========
        ws1 = wb.active
        ws1.title = "Sensitivity_Avg"
        headers1 = [
            'Bits', 'Tolerance_Factor', 'Unique_Pulses', 'L1_Match_Rate(%)',
            'L2_Match_Rate(%)', 'Total_Match_Rate(%)', 'Dict_Size_MB',
            'Compression_Ratio(%)', 'vs_Zlib(%)',
            'MSE_dict', 'MSE_quant', 'PSNR_dict(dB)', 'PSNR_quant(dB)',
            'MaxAbsErr_dict', 'MaxAbsErr_quant',
            'Avg_Quant_Step', 'Effective_Tolerance',
            'Compress_Time_Avg(ms)', 'Decompress_Time_Avg(ms)',
            'Total_Time_Avg(ms)', 'N_Samples'
        ]
        for col, h in enumerate(headers1, 1):
            ws1.cell(row=1, column=col, value=h)
        style_header(ws1, 1, len(headers1))

        row_idx = 2
        for bits in bits_list:
            for factor in tolerance_factors:
                r = sensitivity_avg_results.get((bits, factor))
                if r is None:
                    continue
                values = [
                    r['bits'], r['tolerance_factor'], r['unique_pulses'],
                    r['level1_rate'], r['level2_rate'], r['total_match_rate'],
                    r['compressed_size_MB'], r['compression_ratio'], r['vs_zlib_size'],
                    r['mse_dict'], r['mse_quant'],
                    r['psnr_dict'] if r['psnr_dict'] != float('inf') else 'INF',
                    r['psnr_quant'] if r['psnr_quant'] != float('inf') else 'INF',
                    r['max_abs_error_dict'] if r['max_abs_error_dict'] != float('inf') else 'INF',
                    r['max_abs_error_quant'] if r['max_abs_error_quant'] != float('inf') else 'INF',
                    r['avg_quant_step'], r['effective_tolerance'],
                    r.get('compress_time_ms_avg', 0),
                    r.get('decompress_time_ms_avg', 0),
                    r.get('total_time_ms_avg', 0),
                    r['n_samples']
                ]
                for col, v in enumerate(values, 1):
                    ws1.cell(row=row_idx, column=col, value=v)
                row_idx += 1
        style_data(ws1, 2, row_idx - 1, len(headers1))
        for col in range(1, len(headers1) + 1):
            ws1.column_dimensions[get_column_letter(col)].width = 20

        # ========== Sheet 2: Compression_Avg ==========
        ws2 = wb.create_sheet("Compression_Avg")
        headers2 = [
            'Method', 'Compressed_Size_Avg(MB)', 'Compression_Ratio_Avg(%)',
            'Compress_Time_Avg(ms)', 'Decompress_Time_Avg(ms)', 'Total_Time_Avg(ms)'
        ]
        for col, h in enumerate(headers2, 1):
            ws2.cell(row=1, column=col, value=h)
        style_header(ws2, 1, len(headers2))

        row_idx = 2
        for method_name, data in compression_avg_results.items():
            if data is None:
                ws2.cell(row=row_idx, column=1, value=method_name)
                ws2.cell(row=row_idx, column=2, value="N/A")
                row_idx += 1
                continue
            values = [
                method_name,
                data.get('size_bytes_avg', 0) / 1024 / 1024,
                data.get('compression_ratio_avg', 0),
                data.get('comp_ms_avg', 0),
                data.get('decomp_ms_avg', 0),
                data.get('total_ms_avg', 0)
            ]
            for col, v in enumerate(values, 1):
                ws2.cell(row=row_idx, column=col, value=v)
            row_idx += 1
        style_data(ws2, 2, row_idx - 1, len(headers2))
        for col in range(1, len(headers2) + 1):
            ws2.column_dimensions[get_column_letter(col)].width = 28

        # ========== Sheet 3: PureQuantMSE ==========
        ws3 = wb.create_sheet("PureQuantMSE")
        headers3 = [
            'Bits', 'MSE_quant', 'PSNR_quant(dB)', 'MaxAbsErr_quant',
            'Avg_Quant_Step', 'N_Samples'
        ]
        for col, h in enumerate(headers3, 1):
            ws3.cell(row=1, column=col, value=h)
        style_header(ws3, 1, len(headers3))

        row_idx = 2
        for bits in bits_list:
            pqm = pure_quant_mse.get(bits) if pure_quant_mse else None
            if pqm:
                values = [
                    bits, pqm['mse'],
                    pqm['psnr'] if pqm['psnr'] != float('inf') else 'INF',
                    pqm['max_abs_error'] if pqm['max_abs_error'] != float('inf') else 'INF',
                    pqm['avg_quant_step'], pqm['n_samples']
                ]
            else:
                values = [bits, 'N/A', 'N/A', 'N/A', 'N/A', 'N/A']
            for col, v in enumerate(values, 1):
                ws3.cell(row=row_idx, column=col, value=v)
            row_idx += 1
        style_data(ws3, 2, row_idx - 1, len(headers3))
        for col in range(1, len(headers3) + 1):
            ws3.column_dimensions[get_column_letter(col)].width = 20

        # ========== Sheet 4: Sensitivity_AllRuns ==========
        if all_sensitivity_raw_runs:
            ws4 = wb.create_sheet("Sensitivity_AllRuns")
            headers4 = [
                'Run_ID', 'Bits', 'Tolerance_Factor',
                'Compress_Time(ms)', 'Decompress_Time(ms)', 'Total_Time(ms)',
                'Compressed_Size_MB', 'Compression_Ratio(%)',
                'MSE_dict', 'MSE_quant',
                'PSNR_dict(dB)', 'PSNR_quant(dB)',
                'Unique_Pulses', 'Total_Match_Rate(%)',
            ]
            for col, h in enumerate(headers4, 1):
                ws4.cell(row=1, column=col, value=h)
            style_header(ws4, 1, len(headers4))

            row_idx = 2
            for run_id in range(NUM_REPEATS):
                for bits in bits_list:
                    for factor in tolerance_factors:
                        key = (bits, factor, run_id)
                        r = all_sensitivity_raw_runs.get(key)
                        if r is None:
                            continue
                        values = [
                            run_id + 1, bits, factor,
                            r.get('compress_time_ms', 0),
                            r.get('decompress_time_ms', 0),
                            r.get('total_time_ms', 0),
                            r.get('compressed_size_MB', 0),
                            r.get('compression_ratio', 0),
                            r.get('mse_dict', 0),
                            r.get('mse_quant', 0),
                            r.get('psnr_dict', 0),
                            r.get('psnr_quant', 0),
                            r.get('unique_pulses', 0),
                            r.get('total_match_rate', 0),
                        ]
                        for col, v in enumerate(values, 1):
                            ws4.cell(row=row_idx, column=col, value=v)
                        row_idx += 1
            style_data(ws4, 2, row_idx - 1, len(headers4))
            for col in range(1, len(headers4) + 1):
                ws4.column_dimensions[get_column_letter(col)].width = 20

        # ========== Sheet 5: Compression_AllRuns ==========
        if all_compression_raw_runs:
            ws5 = wb.create_sheet("Compression_AllRuns")
            headers5 = [
                'Run_ID', 'Method', 'Compressed_Size_Bytes',
                'Compress_Time(ms)', 'Decompress_Time(ms)', 'Total_Time(ms)'
            ]
            for col, h in enumerate(headers5, 1):
                ws5.cell(row=1, column=col, value=h)
            style_header(ws5, 1, len(headers5))

            row_idx = 2
            for run_id in range(NUM_REPEATS):
                for method_name in ['LZ4', 'Zlib', 'Specialized Dict']:
                    key = (method_name, run_id)
                    r = all_compression_raw_runs.get(key)
                    if r is None:
                        continue
                    values = [
                        run_id + 1, method_name,
                        r.get('size_bytes', 0),
                        r.get('comp_ms', 0),
                        r.get('decomp_ms', 0),
                        r.get('total_ms', 0)
                    ]
                    for col, v in enumerate(values, 1):
                        ws5.cell(row=row_idx, column=col, value=v)
                    row_idx += 1
            style_data(ws5, 2, row_idx - 1, len(headers5))
            for col in range(1, len(headers5) + 1):
                ws5.column_dimensions[get_column_letter(col)].width = 22

        wb.save(output_path)
        print(f"[Excel] ✓ 成功保存到: {output_path}")

    else:
        # 回退到 CSV
        csv_path = output_path.replace('.xlsx', '.csv')
        print(f"[CSV] openpyxl 不可用，回退到 CSV 格式")
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            f.write("=== Sensitivity Average Results ===\n")
            f.write("Bits,Tolerance_Factor,Unique_Pulses,L1_Rate(%),L2_Rate(%),"
                    "Total_Match_Rate(%),Dict_MB,Compression_Ratio(%),vs_Zlib(%),"
                    "MSE_dict,MSE_quant,PSNR_dict(dB),PSNR_quant(dB),"
                    "Compress_Time_Avg(ms),Decompress_Time_Avg(ms),Total_Time_Avg(ms)\n")
            for bits in bits_list:
                for factor in tolerance_factors:
                    r = sensitivity_avg_results.get((bits, factor))
                    if r is None:
                        continue
                    f.write(f"{r['bits']},{r['tolerance_factor']},{r['unique_pulses']},"
                            f"{r['level1_rate']},{r['level2_rate']},{r['total_match_rate']},"
                            f"{r['compressed_size_MB']},{r['compression_ratio']},{r['vs_zlib_size']},"
                            f"{r['mse_dict']},{r['mse_quant']},"
                            f"{r['psnr_dict']},{r['psnr_quant']},"
                            f"{r.get('compress_time_ms_avg',0)},"
                            f"{r.get('decompress_time_ms_avg',0)},"
                            f"{r.get('total_time_ms_avg',0)}\n")
            f.write("\n=== Compression Average Results ===\n")
            f.write("Method,Size_Avg(MB),Ratio_Avg(%),Comp_Time_Avg(ms),"
                    "Decomp_Time_Avg(ms),Total_Time_Avg(ms)\n")
            for method_name, data in compression_avg_results.items():
                if data is None:
                    continue
                f.write(f"{method_name},"
                        f"{data.get('size_bytes_avg',0)/1024/1024},"
                        f"{data.get('compression_ratio_avg',0)},"
                        f"{data.get('comp_ms_avg',0)},"
                        f"{data.get('decomp_ms_avg',0)},"
                        f"{data.get('total_ms_avg',0)}\n")
        print(f"[CSV] ✓ 成功保存到: {csv_path}")

    print(f"{'=' * 80}\n")
    return output_path

class QasmToPulseConverter:
    def __init__(self, backend=None, qubit_mapping=None, auto_connect=True,
                 include_measurement_pulses=False, quantization_bits=12,
                 tolerance_factor=1.0):
        self.backend = backend if backend else Fake127QPulseV1()
        print(f"Using backend: {self.backend.name}")
        print(f"Backend supports OpenPulse: {self.backend.configuration().open_pulse}")
        self.include_measurement_pulses = include_measurement_pulses
        print(f"Include measurement pulses: {self.include_measurement_pulses}")
        self.quantization_bits = quantization_bits
        self.tolerance_factor = tolerance_factor
        print(f"Quantization bits: {quantization_bits}")
        print(f"Tolerance factor: {tolerance_factor} (二级容差匹配)")
        print(f" => 两级匹配: 量化哈希匹配(一级) + 容差匹配(二级)")
        self.qubit_mapping = qubit_mapping
        self.auto_connect = auto_connect
        if qubit_mapping is not None:
            print(f"Using user-provided qubit mapping: {self.qubit_mapping}")
        else:
            print("Qubit mapping will be determined based on QASM circuit")

    MAX_PLOT_POINTS = 5000

    def _downsample(self, x, y, max_points=None):
        if max_points is None:
            max_points = self.MAX_PLOT_POINTS
        if len(x) <= max_points:
            return x, y
        step = max(len(x) // max_points, 1)
        indices = np.arange(0, len(x), step)
        return x[indices], y[indices]

    def _determine_qubit_mapping(self, num_qubits_needed):
        if self.qubit_mapping is not None:
            if len(self.qubit_mapping) >= num_qubits_needed:
                print(f"Using user-provided qubit mapping: {self.qubit_mapping}")
                if len(self.qubit_mapping) > num_qubits_needed:
                    self.qubit_mapping = {i: self.qubit_mapping[i] for i in range(num_qubits_needed)}
                    print(f"Trimmed user mapping to: {self.qubit_mapping}")
                return
            else:
                print(f"Warning: User mapping has {len(self.qubit_mapping)} qubits but need {num_qubits_needed}")
        if self.auto_connect:
            self.qubit_mapping = get_connected_qubits(self.backend, num_qubits_needed)
            if self.qubit_mapping is None:
                self.qubit_mapping = {i: i for i in range(num_qubits_needed)}
            print(f"Using auto-connected qubit mapping: {self.qubit_mapping}")
        else:
            self.qubit_mapping = {i: i for i in range(num_qubits_needed)}
            print(f"Using default mapping: {self.qubit_mapping}")

    def qasm_to_pulse_waveforms(self, qasm_str: str) -> tuple:
        qc = QuantumCircuit.from_qasm_str(qasm_str)
        print("Original circuit:")
        print(qc)
        num_qubits_in_circuit = qc.num_qubits
        print(f"Circuit uses {num_qubits_in_circuit} qubits")
        self._determine_qubit_mapping(num_qubits_in_circuit)
        print("\nUsing direct qubit mapping (no transpilation)")
        print(f"Logical to physical mapping: {self.qubit_mapping}")
        max_physical_qubit = max(self.qubit_mapping.values()) if self.qubit_mapping else 0
        num_physical_qubits = max_physical_qubit + 1
        num_clbits = qc.num_clbits
        mapped_qc = QuantumCircuit(num_physical_qubits, num_clbits)
        print(f"Mapped circuit has {len(mapped_qc.qubits)} physical qubits and {num_clbits} classical bits")
        for instruction in qc:
            op_name = instruction.operation.name
            if op_name == 'measure':
                if len(instruction.qubits) != 1 or len(instruction.clbits) != 1:
                    print(f"Warning: Unexpected measure operation format: {instruction}")
                    continue
                qubit = instruction.qubits[0]
                clbit = instruction.clbits[0]
                logical_index = qc.qubits.index(qubit)
                if logical_index in self.qubit_mapping:
                    physical_index = self.qubit_mapping[logical_index]
                    mapped_qubit = mapped_qc.qubits[physical_index]
                else:
                    mapped_qubit = mapped_qc.qubits[logical_index]
                mapped_clbit = mapped_qc.clbits[qc.clbits.index(clbit)]
                mapped_qc.measure(mapped_qubit, mapped_clbit)
            else:
                mapped_qubits = []
                for qubit in instruction.qubits:
                    logical_index = qc.qubits.index(qubit)
                    if logical_index in self.qubit_mapping:
                        physical_index = self.qubit_mapping[logical_index]
                        mapped_qubits.append(mapped_qc.qubits[physical_index])
                    else:
                        mapped_qubits.append(mapped_qc.qubits[logical_index])
                mapped_qc.append(instruction.operation, mapped_qubits)
        print("Mapped circuit:")
        print(mapped_qc)
        if not self.include_measurement_pulses:
            pulse_qc = mapped_qc.copy()
            pulse_qc.remove_final_measurements()
            print("Circuit for pulse generation (measurements removed):")
            print(pulse_qc)
        else:
            pulse_qc = mapped_qc
            print("Circuit for pulse generation (including measurements):")
            print(pulse_qc)
        print("\nApplying transpile with optimization_level=0 and no routing")
        try:
            transpiled_qc = transpile(
                pulse_qc, self.backend, optimization_level=0,
                routing_method='none', layout_method='trivial'
            )
        except Exception as e:
            print(f"Routing failed, using basic transpile: {e}")
            transpiled_qc = transpile(pulse_qc, self.backend, optimization_level=0)
        print("Transpiled circuit:")
        print(transpiled_qc)
        print(f"Transpiled circuit uses {len(transpiled_qc.qubits)} qubits")
        sched = schedule(transpiled_qc, self.backend)
        print("\n=== Schedule Analysis ===")
        qubit_usage = set()
        for time, inst in sched.instructions:
            if isinstance(inst, Play):
                channel = inst.channel
                if hasattr(channel, 'index'):
                    qubit = channel.index
                    qubit_usage.add(qubit)
        print(f"Qubits used in schedule: {sorted(qubit_usage)}")
        print(f"Our mapped qubits: {list(self.qubit_mapping.values())}")
        pulse_arrays = {}
        qubit_channels = {}
        for time, inst in sched.instructions:
            if isinstance(inst, Play):
                channel = inst.channel
                if hasattr(channel, 'index'):
                    qubit = channel.index
                    if qubit not in qubit_channels:
                        qubit_channels[qubit] = []
                    qubit_channels[qubit].append((time, inst))
        for qubit, instructions in qubit_channels.items():
            instructions.sort(key=lambda x: x[0])
            total_duration = 0
            for time, inst in instructions:
                pulse_obj = inst.pulse
                if isinstance(pulse_obj, Waveform):
                    duration = len(pulse_obj.samples)
                elif hasattr(pulse_obj, 'get_waveform'):
                    try:
                        duration = len(pulse_obj.get_waveform().samples)
                    except:
                        duration = pulse_obj.duration if hasattr(pulse_obj, 'duration') else 0
                elif hasattr(pulse_obj, 'duration'):
                    duration = pulse_obj.duration
                else:
                    duration = 0
                end_time = time + duration
                if end_time > total_duration:
                    total_duration = end_time
            pulse_array = np.zeros(total_duration, dtype=complex)
            for time, inst in instructions:
                pulse_obj = inst.pulse
                if isinstance(pulse_obj, Waveform):
                    pulse_data = pulse_obj.samples
                    duration = len(pulse_data)
                elif hasattr(pulse_obj, 'get_waveform'):
                    try:
                        waveform = pulse_obj.get_waveform()
                        pulse_data = waveform.samples
                        duration = len(pulse_data)
                    except Exception as e:
                        print(f"Error converting parametric pulse to waveform: {e}")
                        continue
                else:
                    print(f"Unsupported pulse type: {type(pulse_obj)}")
                    continue
                start_idx = time
                end_idx = time + duration
                if end_idx <= total_duration:
                    pulse_array[start_idx:end_idx] = pulse_data
                else:
                    print(f"Warning: Pulse write out of bounds for qubit {qubit} at {time}")
            pulse_arrays[qubit] = pulse_array
        print(f"\nGenerated pulse arrays for {len(pulse_arrays)} qubits: {list(pulse_arrays.keys())}")
        filtered_pulse_arrays = {}
        for qubit in self.qubit_mapping.values():
            if qubit in pulse_arrays:
                filtered_pulse_arrays[qubit] = pulse_arrays[qubit]
            else:
                filtered_pulse_arrays[qubit] = np.array([], dtype=complex)
        print(f"Filtered to {len(filtered_pulse_arrays)} mapped qubits: {list(filtered_pulse_arrays.keys())}")
        gate_pulses = filtered_pulse_arrays
        measurement_pulses = {}
        combined_pulses = filtered_pulse_arrays
        return {
            'gate_pulses': gate_pulses,
            'measurement_pulses': measurement_pulses,
            'combined_pulses': combined_pulses
        }, sched

    def envelope_to_real_waveforms(self, pulse_arrays):
        real_waveforms = {}
        config = self.backend.configuration()
        defaults = self.backend.defaults()
        dt = config.dt
        for qubit, envelope in pulse_arrays.items():
            try:
                qubit_freq = defaults.qubit_freq_est[qubit]
            except (AttributeError, IndexError):
                qubit_freq = 5.0e9
            t = np.arange(len(envelope)) * dt
            carrier = np.exp(2j * np.pi * qubit_freq * t)
            real_waveform = envelope * carrier
            real_waveforms[qubit] = real_waveform
            print(f"[内存监控] 量子位 {qubit} 真实波形: {len(real_waveform)} 样本, "
                  f"占用 {real_waveform.nbytes/1024/1024:.2f} MB")
        return real_waveforms

    def plot_real_waveforms(self, real_waveforms, title_suffix=""):
        if not real_waveforms:
            print("No real waveform data to plot.")
            return
        dt = self.backend.configuration().dt
        num_qubits = len(real_waveforms)
        fig, axes = plt.subplots(num_qubits, 1, figsize=(12, 4 * num_qubits))
        if num_qubits == 1:
            axes = [axes]
        for i, (qubit, waveform) in enumerate(real_waveforms.items()):
            t_ns = np.arange(len(waveform)) * dt * 1e9
            t_plot, w_plot = self._downsample(t_ns, np.real(waveform))
            axes[i].plot(t_plot, w_plot, 'b-', linewidth=1.5, label='Real Waveform')
            axes[i].set_title(f'Qubit {qubit} - Real Waveform (Modulated){title_suffix}')
            axes[i].set_xlabel('Time (ns)')
            axes[i].set_ylabel('Amplitude')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend()
            try:
                defaults = self.backend.defaults()
                qubit_freq = defaults.qubit_freq_est[qubit]
                axes[i].text(0.02, 0.95, f'Frequency: {qubit_freq / 1e9:.2f} GHz',
                             transform=axes[i].transAxes, fontsize=10,
                             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
            except:
                pass
        plt.tight_layout()
        plt.show()

    def plot_comparison(self, pulse_arrays, real_waveforms):
        if not pulse_arrays or not real_waveforms:
            print("No data to plot.")
            return
        dt = self.backend.configuration().dt
        num_qubits = len(pulse_arrays)
        fig, axes = plt.subplots(num_qubits, 2, figsize=(15, 4 * num_qubits))
        if num_qubits == 1:
            axes = axes.reshape(1, -1)
        for i, qubit in enumerate(pulse_arrays.keys()):
            envelope = pulse_arrays[qubit]
            real_waveform = real_waveforms[qubit]
            t_ns = np.arange(len(envelope)) * dt * 1e9
            t_env, env_i = self._downsample(t_ns, np.real(envelope))
            _, env_q = self._downsample(t_ns, np.imag(envelope))
            t_real, real_i = self._downsample(t_ns, np.real(real_waveform))
            axes[i, 0].plot(t_env, env_i, 'g-', linewidth=2, label='Envelope (I)')
            axes[i, 0].plot(t_env, env_q, 'r-', linewidth=2, label='Envelope (Q)')
            axes[i, 0].set_title(f'Qubit {qubit} - Baseband Envelope')
            axes[i, 0].set_xlabel('Time (ns)')
            axes[i, 0].set_ylabel('Amplitude')
            axes[i, 0].grid(True, alpha=0.3)
            axes[i, 0].legend()
            axes[i, 1].plot(t_real, real_i, 'b-', linewidth=1.0, label='Real Waveform')
            axes[i, 1].set_title(f'Qubit {qubit} - Modulated Waveform')
            axes[i, 1].set_xlabel('Time (ns)')
            axes[i, 1].set_ylabel('Amplitude')
            axes[i, 1].grid(True, alpha=0.3)
            axes[i, 1].legend()
            try:
                defaults = self.backend.defaults()
                qubit_freq = defaults.qubit_freq_est[qubit]
                axes[i, 1].text(0.02, 0.95, f'Frequency: {qubit_freq / 1e9:.2f} GHz',
                                 transform=axes[i, 1].transAxes, fontsize=10,
                                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
            except:
                pass
        plt.tight_layout()
        plt.show()

    def analyze_real_waveforms(self, real_waveforms):
        print("\n=== Real Waveform Analysis ===")
        dt = self.backend.configuration().dt
        for qubit, waveform in real_waveforms.items():
            try:
                defaults = self.backend.defaults()
                qubit_freq = defaults.qubit_freq_est[qubit]
            except:
                qubit_freq = 5.0e9
            print(f"Qubit {qubit}:")
            print(f"  Total duration: {len(waveform)} samples ({len(waveform) * dt * 1e9:.2f} ns)")
            print(f"  Carrier frequency: {qubit_freq / 1e9:.2f} GHz")

    # ========================================================================
    # Zlib 压缩/解压
    # ========================================================================
    def _compress_pulse_dict_zlib(self, pulse_dict, dict_name, silent=False):
        if not pulse_dict:
            return {}, 0.0, 0.0
        compressed = {}
        original_total = 0.0
        compressed_total = 0.0
        if not silent:
            print(f"\n[压缩统计-Zlib] 开始压缩 {dict_name} ...")
        for qubit, arr in pulse_dict.items():
            original_bytes = arr.nbytes
            original_total += original_bytes
            arr_bytes = arr.tobytes()
            compressed_bytes = zlib.compress(arr_bytes)
            compressed_size = len(compressed_bytes)
            compressed_total += compressed_size
            compressed[qubit] = {
                'data': compressed_bytes,
                'shape': arr.shape,
                'dtype': str(arr.dtype)
            }
            if not silent:
                ratio = (1 - compressed_size / original_bytes) * 100 if original_bytes > 0 else 0
                print(f"  量子位 {qubit}: 原始 {original_bytes / 1024 / 1024:.4f} MB, "
                      f"压缩后 {compressed_size / 1024 / 1024:.4f} MB, 压缩率 {ratio:.1f}%")
        if not silent:
            total_ratio = (1 - compressed_total / original_total) * 100 if original_total > 0 else 0
            print(f"  {dict_name} 总体: 原始 {original_total / 1024 / 1024:.4f} MB, "
                  f"压缩后 {compressed_total / 1024 / 1024:.4f} MB, 压缩率 {total_ratio:.1f}%")
        return compressed, original_total, compressed_total

    def _decompress_pulse_dict_zlib(self, compressed_dict, dict_name, silent=False):
        if not compressed_dict:
            return {}, 0.0
        start_time = time.perf_counter()
        restored = {}
        for qubit, item in compressed_dict.items():
            arr_bytes = zlib.decompress(item['data'])
            arr = np.frombuffer(arr_bytes, dtype=np.dtype(item['dtype'])).reshape(item['shape'])
            restored[qubit] = arr
        end_time = time.perf_counter()
        elapsed_ms = (end_time - start_time) * 1000
        if not silent:
            print(f"[解压统计-Zlib] {dict_name} 解压耗时: {elapsed_ms:.2f} ms")
        return restored, elapsed_ms

    # ========================================================================
    # LZ4 压缩/解压方法
    # ========================================================================
    def _compress_pulse_dict_lz4(self, pulse_dict, dict_name, silent=False):
        if not pulse_dict:
            return {}, 0.0, 0.0
        if not LZ4_AVAILABLE:
            if not silent:
                print(f"[压缩统计-LZ4] LZ4 库不可用，跳过 LZ4 压缩。")
            return {}, 0.0, 0.0
        compressed = {}
        original_total = 0.0
        compressed_total = 0.0
        if not silent:
            print(f"\n[压缩统计-LZ4] 开始压缩 {dict_name} ...")
        for qubit, arr in pulse_dict.items():
            original_bytes = arr.nbytes
            original_total += original_bytes
            arr_bytes = arr.tobytes()
            compressed_bytes = lz4_frame.compress(arr_bytes)
            compressed_size = len(compressed_bytes)
            compressed_total += compressed_size
            compressed[qubit] = {
                'data': compressed_bytes,
                'shape': arr.shape,
                'dtype': str(arr.dtype)
            }
            if not silent:
                ratio = (1 - compressed_size / original_bytes) * 100 if original_bytes > 0 else 0
                print(f"  量子位 {qubit}: 原始 {original_bytes / 1024 / 1024:.4f} MB, "
                      f"压缩后 {compressed_size / 1024 / 1024:.4f} MB, 压缩率 {ratio:.1f}%")
        if not silent:
            total_ratio = (1 - compressed_total / original_total) * 100 if original_total > 0 else 0
            print(f"  {dict_name} 总体: 原始 {original_total / 1024 / 1024:.4f} MB, "
                  f"压缩后 {compressed_total / 1024 / 1024:.4f} MB, 压缩率 {total_ratio:.1f}%")
        return compressed, original_total, compressed_total

    def _decompress_pulse_dict_lz4(self, compressed_dict, dict_name, silent=False):
        if not compressed_dict:
            return {}, 0.0
        if not LZ4_AVAILABLE:
            if not silent:
                print(f"[解压统计-LZ4] LZ4 库不可用，跳过。")
            return {}, 0.0
        start_time = time.perf_counter()
        restored = {}
        for qubit, item in compressed_dict.items():
            arr_bytes = lz4_frame.decompress(item['data'])
            arr = np.frombuffer(arr_bytes, dtype=np.dtype(item['dtype'])).reshape(item['shape'])
            restored[qubit] = arr
        end_time = time.perf_counter()
        elapsed_ms = (end_time - start_time) * 1000
        if not silent:
            print(f"[解压统计-LZ4] {dict_name} 解压耗时: {elapsed_ms:.2f} ms")
        return restored, elapsed_ms

    # ========================================================================
    # [MODIFIED] _build_pulse_dictionary - 返回 stats 字典
    # ========================================================================
    def _build_pulse_dictionary(self, pulse_arrays, sched):
        channel_pulses = {}
        for time, inst in sched.instructions:
            if isinstance(inst, Play):
                channel = inst.channel
                if hasattr(channel, 'index'):
                    qubit = channel.index
                    if qubit not in pulse_arrays:
                        continue
                    pulse_obj = inst.pulse
                    if isinstance(pulse_obj, Waveform):
                        samples = pulse_obj.samples
                    else:
                        try:
                            samples = pulse_obj.get_waveform().samples
                        except:
                            continue
                    duration = len(samples)
                    channel_pulses.setdefault(qubit, []).append({
                        'start': time, 'end': time + duration, 'duration': duration
                    })
        pulse_dict = {}
        quantized_key_map = {}
        unique_pulse_list = []
        unique_pulse_samples = {}
        next_id = 0
        temp_instructions = {}
        stats = {'total_pulses': 0, 'level1_matches': 0, 'level2_matches': 0, 'unique_pulses': 0}
        all_quant_steps = []
        quantization_bits = self.quantization_bits
        tolerance_factor = self.tolerance_factor
        for qubit, pulses in channel_pulses.items():
            if qubit not in pulse_arrays:
                continue
            arr = pulse_arrays[qubit]
            instructions = []
            for p in pulses:
                start = p['start']
                end = p['end']
                duration = p['duration']
                if start < 0 or end > len(arr):
                    continue
                actual_samples = arr[start:end]
                if len(actual_samples) != duration:
                    continue
                stats['total_pulses'] += 1
                quantized_key, scale, max_val, quant_step = quantize_waveform(
                    actual_samples, bits=quantization_bits)
                all_quant_steps.append(quant_step)
                matched_id = None
                match_level = None
                if quantized_key in quantized_key_map:
                    matched_id = quantized_key_map[quantized_key]
                    match_level = 1
                    stats['level1_matches'] += 1
                if matched_id is None and tolerance_factor > 0:
                    tolerance = tolerance_factor * quant_step
                    for candidate_id in unique_pulse_list:
                        candidate_samples = unique_pulse_samples[candidate_id]
                        is_match, max_diff = tolerance_match(actual_samples, candidate_samples, tolerance)
                        if is_match:
                            matched_id = candidate_id
                            match_level = 2
                            stats['level2_matches'] += 1
                            break
                if matched_id is None:
                    matched_id = next_id
                    quantized_key_map[quantized_key] = matched_id
                    pulse_dict[matched_id] = actual_samples.copy()
                    unique_pulse_list.append(matched_id)
                    unique_pulse_samples[matched_id] = actual_samples.copy()
                    next_id += 1
                    stats['unique_pulses'] += 1
                    match_level = 0
                instructions.append(('pulse', matched_id, start, duration))
            temp_instructions[qubit] = instructions
        stats['avg_quant_step'] = float(np.mean(all_quant_steps)) if all_quant_steps else 0.0
        stats['effective_tolerance'] = stats['avg_quant_step'] * tolerance_factor
        stats['quantization_bits'] = quantization_bits
        stats['tolerance_factor'] = tolerance_factor
        total = stats['total_pulses']
        l1 = stats['level1_matches']
        l2 = stats['level2_matches']
        unique = stats['unique_pulses']
        print(f"\n[两级匹配统计] bits={quantization_bits}, tolerance_factor={tolerance_factor}")
        print(f"  总脉冲数: {total}")
        if total > 0:
            print(f"  一级量化匹配: {l1} ({l1 / total * 100:.1f}%)")
            print(f"  二级容差匹配: {l2} ({l2 / total * 100:.1f}%)")
        else:
            print(f"  一级量化匹配: 0")
            print(f"  二级容差匹配: 0")
        print(f"  唯一脉冲数: {unique}")
        total_matches = l1 + l2
        if total > 0:
            print(f"  总匹配次数: {total_matches} ({total_matches / total * 100:.1f}%)")
        else:
            print(f"  总匹配次数: 0")
        print(f"  平均量化步长: {stats['avg_quant_step']:.6e}")
        print(f"  有效容差: {stats['effective_tolerance']:.6e}")
        total_lengths = {}
        channel_instructions = {}
        for qubit, instructions in temp_instructions.items():
            channel_instructions[qubit] = instructions
            arr_len = len(pulse_arrays[qubit])
            max_end_time = 0
            for instr in instructions:
                end_time = instr[2] + instr[3]
                if end_time > max_end_time:
                    max_end_time = end_time
            total_lengths[qubit] = max(arr_len, max_end_time)
        for qubit, arr in pulse_arrays.items():
            if qubit not in total_lengths:
                total_lengths[qubit] = len(arr)
                channel_instructions[qubit] = []
        return pulse_dict, channel_instructions, total_lengths, stats

    def _encode_pulse_dict(self, pulse_dict, channel_instructions, total_lengths):
        data = {
            'pulse_dict': {id: arr.tobytes() for id, arr in pulse_dict.items()},
            'pulse_shapes': {id: arr.shape for id, arr in pulse_dict.items()},
            'pulse_dtypes': {id: str(arr.dtype) for id, arr in pulse_dict.items()},
            'instructions': channel_instructions,
            'total_lengths': total_lengths,
            'quantization_bits': self.quantization_bits,
            'tolerance_factor': self.tolerance_factor
        }
        compressed = zlib.compress(pickle.dumps(data))
        return compressed

    def _decode_pulse_dict(self, encoded_bytes):
        data = pickle.loads(zlib.decompress(encoded_bytes))
        pulse_dict = {}
        for id, arr_bytes in data['pulse_dict'].items():
            shape = data['pulse_shapes'][id]
            dtype = np.dtype(data['pulse_dtypes'][id])
            pulse_dict[id] = np.frombuffer(arr_bytes, dtype=dtype).reshape(shape)
        channel_instructions = data['instructions']
        total_lengths = data['total_lengths']
        restored = {}
        for qubit, instrs in channel_instructions.items():
            total_len = total_lengths[qubit]
            waveform = np.zeros(total_len, dtype=complex)
            for instr in instrs:
                if instr[0] != 'pulse':
                    continue
                pulse_id = instr[1]
                start_time = instr[2]
                duration = instr[3]
                pulse = pulse_dict[pulse_id]
                if start_time + duration > total_len:
                    print(f"警告: 量子位 {qubit} 脉冲 (id={pulse_id}) 在 {start_time} 处超出波形长度 {total_len}")
                    continue
                waveform[start_time: start_time + duration] = pulse
            restored[qubit] = waveform
        for qubit, length in total_lengths.items():
            if qubit not in restored:
                restored[qubit] = np.zeros(length, dtype=complex)
        return restored

    # ========================================================================
    # [MODIFIED] 三方对比: LZ4 vs Zlib vs 专用压缩 - 每种方法重复 NUM_REPEATS 次
    # ========================================================================
    def _analyze_compression_comparison(self, gate_pulses, sched):
        print("\n" + "=" * 80)
        print(f"Compression Analysis: LZ4 vs Zlib vs Specialized Dictionary (Gate Pulses)")
        print(f"Each method repeated {NUM_REPEATS} times, reporting averages.")
        print("=" * 80)
        orig_size = sum(arr.nbytes for arr in gate_pulses.values())
        print(f"Original Gate Pulses Size: {orig_size / 1024 / 1024:.4f} MB")

        results = {}
        all_raw_runs = {}  # 存储 (method, run_id) -> raw_result

        # ---------- LZ4 ----------
        if LZ4_AVAILABLE:
            lz4_sizes = []
            lz4_comp_times = []
            lz4_decomp_times = []
            lz4_total_times = []
            for run_id in range(NUM_REPEATS):
                t0 = time.perf_counter()
                comp_lz4_dict, _, size_lz4 = self._compress_pulse_dict_lz4(gate_pulses, "lz4_check", silent=True)
                t1 = time.perf_counter()
                time_lz4_comp_ms = (t1 - t0) * 1000
                t0 = time.perf_counter()
                self._decompress_pulse_dict_lz4(comp_lz4_dict, "check", silent=True)
                t1 = time.perf_counter()
                time_lz4_decomp_ms = (t1 - t0) * 1000
                lz4_sizes.append(size_lz4)
                lz4_comp_times.append(time_lz4_comp_ms)
                lz4_decomp_times.append(time_lz4_decomp_ms)
                lz4_total_times.append(time_lz4_comp_ms + time_lz4_decomp_ms)
                all_raw_runs[('LZ4', run_id)] = {
                    'size_bytes': size_lz4,
                    'comp_ms': time_lz4_comp_ms,
                    'decomp_ms': time_lz4_decomp_ms,
                    'total_ms': time_lz4_comp_ms + time_lz4_decomp_ms,
                }
            results['LZ4'] = {
                'size_bytes_avg': np.mean(lz4_sizes),
                'comp_ms_avg': np.mean(lz4_comp_times),
                'decomp_ms_avg': np.mean(lz4_decomp_times),
                'total_ms_avg': np.mean(lz4_total_times),
                'compression_ratio_avg': (1 - np.mean(lz4_sizes) / orig_size) * 100 if orig_size > 0 else 0,
            }
        else:
            results['LZ4'] = None
            print("[WARNING] LZ4 不可用，跳过 LZ4 对比。")

        # ---------- Zlib ----------
        zlib_sizes = []
        zlib_comp_times = []
        zlib_decomp_times = []
        zlib_total_times = []
        for run_id in range(NUM_REPEATS):
            t0 = time.perf_counter()
            comp_zlib_dict, _, size_zlib = self._compress_pulse_dict_zlib(gate_pulses, "zlib_check", silent=True)
            t1 = time.perf_counter()
            time_zlib_comp_ms = (t1 - t0) * 1000
            t0 = time.perf_counter()
            self._decompress_pulse_dict_zlib(comp_zlib_dict, "check", silent=True)
            t1 = time.perf_counter()
            time_zlib_decomp_ms = (t1 - t0) * 1000
            zlib_sizes.append(size_zlib)
            zlib_comp_times.append(time_zlib_comp_ms)
            zlib_decomp_times.append(time_zlib_decomp_ms)
            zlib_total_times.append(time_zlib_comp_ms + time_zlib_decomp_ms)
            all_raw_runs[('Zlib', run_id)] = {
                'size_bytes': size_zlib,
                'comp_ms': time_zlib_comp_ms,
                'decomp_ms': time_zlib_decomp_ms,
                'total_ms': time_zlib_comp_ms + time_zlib_decomp_ms,
            }
        results['Zlib'] = {
            'size_bytes_avg': np.mean(zlib_sizes),
            'comp_ms_avg': np.mean(zlib_comp_times),
            'decomp_ms_avg': np.mean(zlib_decomp_times),
            'total_ms_avg': np.mean(zlib_total_times),
            'compression_ratio_avg': (1 - np.mean(zlib_sizes) / orig_size) * 100 if orig_size > 0 else 0,
        }

        # ---------- 专用字典 ----------
        try:
            pd_sizes = []
            pd_comp_times = []
            pd_decomp_times = []
            pd_total_times = []
            for run_id in range(NUM_REPEATS):
                t0 = time.perf_counter()
                p_dict, instrs, lengths, _ = self._build_pulse_dictionary(gate_pulses, sched)
                encoded_bytes = self._encode_pulse_dict(p_dict, instrs, lengths)
                size_pd = len(encoded_bytes)
                t1 = time.perf_counter()
                time_pd_comp_ms = (t1 - t0) * 1000
                t0 = time.perf_counter()
                self._decode_pulse_dict(encoded_bytes)
                t1 = time.perf_counter()
                time_pd_decomp_ms = (t1 - t0) * 1000
                pd_sizes.append(size_pd)
                pd_comp_times.append(time_pd_comp_ms)
                pd_decomp_times.append(time_pd_decomp_ms)
                pd_total_times.append(time_pd_comp_ms + time_pd_decomp_ms)
                all_raw_runs[('Specialized Dict', run_id)] = {
                    'size_bytes': size_pd,
                    'comp_ms': time_pd_comp_ms,
                    'decomp_ms': time_pd_decomp_ms,
                    'total_ms': time_pd_comp_ms + time_pd_decomp_ms,
                }
            results['Specialized Dict'] = {
                'size_bytes_avg': np.mean(pd_sizes),
                'comp_ms_avg': np.mean(pd_comp_times),
                'decomp_ms_avg': np.mean(pd_decomp_times),
                'total_ms_avg': np.mean(pd_total_times),
                'compression_ratio_avg': (1 - np.mean(pd_sizes) / orig_size) * 100 if orig_size > 0 else 0,
            }
        except Exception as e:
            print(f"Specialized Compression Failed: {e}")
            results['Specialized Dict'] = None

        # ---------- 统一输出 ----------
        method_names = [k for k, v in results.items() if v is not None]
        col_w = 22
        header = f"{'Metric':<30} | " + " | ".join(f"{name:<{col_w}}" for name in method_names)
        print(f"\n{header}")
        print("-" * (32 + 3 + (col_w + 3) * len(method_names)))
        for metric_key, metric_name, fmt in [
            ('size_bytes_avg', f'Avg Compressed Size (MB) [{NUM_REPEATS} runs]', '.4f'),
            ('comp_ms_avg', f'Avg Compression Time (ms) [{NUM_REPEATS} runs]', '.2f'),
            ('decomp_ms_avg', f'Avg Decompression Time (ms) [{NUM_REPEATS} runs]', '.2f'),
            ('total_ms_avg', f'Avg Total Time (ms) [{NUM_REPEATS} runs]', '.2f'),
        ]:
            row = f"{metric_name:<30} | "
            for name in method_names:
                val = results[name][metric_key]
                if 'size' in metric_key:
                    val = val / 1024 / 1024
                row += f"{val:<{col_w}{fmt}} | "
            print(row)
        row = f"{'Avg Compression Ratio (%)':<30} | "
        for name in method_names:
            val = results[name]['compression_ratio_avg']
            row += f"{val:<{col_w}.1f} | "
        print(row)
        print("-" * (32 + 3 + (col_w + 3) * len(method_names)))

        valid = {k: v for k, v in results.items() if v is not None}
        if valid:
            best_size = min(valid, key=lambda k: valid[k]['size_bytes_avg'])
            best_speed = min(valid, key=lambda k: valid[k]['total_ms_avg'])
            print(f"\n结论:")
            print(f"  最小压缩体积: {best_size} ({valid[best_size]['size_bytes_avg'] / 1024 / 1024:.4f} MB)")
            print(f"  最快处理速度: {best_speed} ({valid[best_speed]['total_ms_avg']:.2f} ms)")
        print("=" * 80 + "\n")

        size_lz4_out = results.get('LZ4', {}).get('size_bytes_avg', 0) if results.get('LZ4') else 0
        size_zlib_out = results['Zlib']['size_bytes_avg']
        size_pd_out = results.get('Specialized Dict', {}).get('size_bytes_avg', 0) if results.get('Specialized Dict') else 0
        return size_lz4_out, size_zlib_out, size_pd_out, results, all_raw_runs

    # ========================================================================
    # [MODIFIED] 量化位深度敏感性分析 - 每个配置重复 NUM_REPEATS 次
    # ========================================================================
    def _analyze_quantization_sensitivity(self, gate_pulses, sched, bits_range=None, tolerance_factors=None):
        if bits_range is None:
            bits_range = range(8, 17)
        if tolerance_factors is None:
            tolerance_factors = [0, 0.5, 1.0, 2.0]
        orig_size = sum(arr.nbytes for arr in gate_pulses.values())
        orig_size_MB = orig_size / 1024 / 1024

        # 基线: Zlib 和 LZ4 (不依赖量化位深度, 也重复 NUM_REPEATS 次)
        zlib_sizes = []
        zlib_comp_times = []
        zlib_decomp_times = []
        for _ in range(NUM_REPEATS):
            t0 = time.perf_counter()
            comp_zlib, _, size_zlib = self._compress_pulse_dict_zlib(gate_pulses, "ref", silent=True)
            t1 = time.perf_counter()
            zlib_comp_times.append((t1 - t0) * 1000)
            t0 = time.perf_counter()
            self._decompress_pulse_dict_zlib(comp_zlib, "ref", silent=True)
            t1 = time.perf_counter()
            zlib_decomp_times.append((t1 - t0) * 1000)
            zlib_sizes.append(size_zlib)
        size_zlib = np.mean(zlib_sizes)
        size_zlib_MB = size_zlib / 1024 / 1024
        zlib_ratio = (1 - size_zlib / orig_size) * 100 if orig_size > 0 else 0

        size_lz4 = 0.0
        size_lz4_MB = 0.0
        lz4_ratio = 0.0
        if LZ4_AVAILABLE:
            lz4_sizes = []
            for _ in range(NUM_REPEATS):
                _, _, sz = self._compress_pulse_dict_lz4(gate_pulses, "ref", silent=True)
                lz4_sizes.append(sz)
            size_lz4 = np.mean(lz4_sizes)
            size_lz4_MB = size_lz4 / 1024 / 1024
            lz4_ratio = (1 - size_lz4 / orig_size) * 100 if orig_size > 0 else 0

        orig_bits = self.quantization_bits
        orig_factor = self.tolerance_factor

        all_avg_results = {}       # (bits, factor) -> averaged result dict
        all_raw_runs = {}          # (bits, factor, run_id) -> raw result dict

        print("\n" + "=" * 100)
        print(f"QUANTIZATION BIT DEPTH SENSITIVITY ANALYSIS (with MSE, {NUM_REPEATS} runs averaged)")
        print("=" * 100)
        print(f"Original Gate Pulses Size: {orig_size_MB:.4f} MB")
        print(f"Zlib Compressed: {size_zlib_MB:.4f} MB (avg ratio: {zlib_ratio:.1f}%)")
        if LZ4_AVAILABLE:
            print(f"LZ4 Compressed: {size_lz4_MB:.4f} MB (avg ratio: {lz4_ratio:.1f}%)")
        print(f"Bits range: {min(bits_range)} ~ {max(bits_range)}")
        print(f"Tolerance factors: {tolerance_factors}")
        print(f"Each (bits, factor) config repeated {NUM_REPEATS} times")
        print("=" * 100)

        # 预计算纯量化 MSE
        pure_quant_mse = {}
        print("\n[预计算] 纯量化 MSE (Pure Quantization MSE)...")
        for bits in bits_range:
            pqm = compute_pure_quantization_mse(gate_pulses, bits)
            pure_quant_mse[bits] = pqm
            print(f"  bits={bits}: MSE_quant={pqm['mse']:.4e}, "
                  f"PSNR={pqm['psnr']:.1f} dB, "
                  f"MaxErr={pqm['max_abs_error']:.4e}, "
                  f"quant_step={pqm['avg_quant_step']:.2e}")
        print()

        for factor in tolerance_factors:
            for bits in bits_range:
                self.quantization_bits = bits
                self.tolerance_factor = factor

                # 每个配置重复 NUM_REPEATS 次
                run_results = []
                for run_id in range(NUM_REPEATS):
                    try:
                        t0 = time.perf_counter()
                        p_dict, instrs, lengths, stats = self._build_pulse_dictionary(gate_pulses, sched)
                        encoded = self._encode_pulse_dict(p_dict, instrs, lengths)
                        t1 = time.perf_counter()
                        compress_time_ms = (t1 - t0) * 1000

                        size_pd = len(encoded)
                        size_pd_MB = size_pd / 1024 / 1024
                        pd_ratio = (1 - size_pd / orig_size) * 100 if orig_size > 0 else 0

                        t0 = time.perf_counter()
                        restored_pulses = self._decode_pulse_dict(encoded)
                        t1 = time.perf_counter()
                        decompress_time_ms = (t1 - t0) * 1000

                        mse_dict_metrics = compute_mse_between_waveforms(gate_pulses, restored_pulses)
                        mse_quant_metrics = pure_quant_mse[bits]

                        total = stats['total_pulses']
                        l1 = stats['level1_matches']
                        l2 = stats['level2_matches']
                        unique = stats['unique_pulses']

                        single_run = {
                            'bits': bits,
                            'tolerance_factor': factor,
                            'total_pulses': total,
                            'level1_matches': l1,
                            'level2_matches': l2,
                            'unique_pulses': unique,
                            'level1_rate': l1 / total * 100 if total > 0 else 0,
                            'level2_rate': l2 / total * 100 if total > 0 else 0,
                            'total_match_rate': (l1 + l2) / total * 100 if total > 0 else 0,
                            'dict_size': unique,
                            'compressed_size_MB': size_pd_MB,
                            'compression_ratio': pd_ratio,
                            'avg_quant_step': stats['avg_quant_step'],
                            'effective_tolerance': stats['effective_tolerance'],
                            'vs_zlib_size': (1 - size_pd / size_zlib) * 100 if size_zlib > 0 else 0,
                            'mse_dict': mse_dict_metrics['mse'],
                            'mse_dict_per_qubit': mse_dict_metrics['mse_per_qubit'],
                            'max_abs_error_dict': mse_dict_metrics['max_abs_error'],
                            'max_abs_error_dict_per_qubit': mse_dict_metrics['max_abs_error_per_qubit'],
                            'psnr_dict': mse_dict_metrics['psnr'],
                            'mse_quant': mse_quant_metrics['mse'],
                            'mse_quant_per_qubit': mse_quant_metrics['mse_per_qubit'],
                            'max_abs_error_quant': mse_quant_metrics['max_abs_error'],
                            'max_abs_error_quant_per_qubit': mse_quant_metrics['max_abs_error_per_qubit'],
                            'psnr_quant': mse_quant_metrics['psnr'],
                            'n_samples': mse_dict_metrics['n_samples'],
                            'compress_time_ms': compress_time_ms,
                            'decompress_time_ms': decompress_time_ms,
                            'total_time_ms': compress_time_ms + decompress_time_ms,
                        }
                        run_results.append(single_run)
                        all_raw_runs[(bits, factor, run_id)] = single_run

                    except Exception as e:
                        print(f"  [ERROR] bits={bits}, factor={factor}, run={run_id+1}: {e}")

                if run_results:
                    # 计算平均值
                    avg_result = {}
                    numeric_keys = [
                        'bits', 'tolerance_factor', 'total_pulses', 'level1_matches',
                        'level2_matches', 'unique_pulses', 'level1_rate', 'level2_rate',
                        'total_match_rate', 'dict_size', 'compressed_size_MB',
                        'compression_ratio', 'avg_quant_step', 'effective_tolerance',
                        'vs_zlib_size', 'mse_dict', 'max_abs_error_dict',
                        'psnr_dict', 'mse_quant', 'max_abs_error_quant',
                        'psnr_quant', 'n_samples',
                        'compress_time_ms', 'decompress_time_ms', 'total_time_ms',
                    ]
                    for key in numeric_keys:
                        vals = [r[key] for r in run_results if key in r]
                        if vals:
                            if key in ['bits', 'tolerance_factor']:
                                avg_result[key] = vals[0]  # 整数不变
                            else:
                                avg_result[key] = float(np.mean(vals))
                        else:
                            avg_result[key] = 0

                    # 复数/字典类型特殊处理: 取第一次运行的值（确定性结果）
                    avg_result['mse_dict_per_qubit'] = run_results[0].get('mse_dict_per_qubit', {})
                    avg_result['max_abs_error_dict_per_qubit'] = run_results[0].get('max_abs_error_dict_per_qubit', {})
                    avg_result['mse_quant_per_qubit'] = run_results[0].get('mse_quant_per_qubit', {})
                    avg_result['max_abs_error_quant_per_qubit'] = run_results[0].get('max_abs_error_quant_per_qubit', {})

                    # 额外添加平均值标注
                    avg_result['compress_time_ms_avg'] = avg_result['compress_time_ms']
                    avg_result['decompress_time_ms_avg'] = avg_result['decompress_time_ms']
                    avg_result['total_time_ms_avg'] = avg_result['total_time_ms']

                    all_avg_results[(bits, factor)] = avg_result
                else:
                    all_avg_results[(bits, factor)] = {
                        'bits': bits, 'tolerance_factor': factor,
                        'total_pulses': 0, 'level1_matches': 0, 'level2_matches': 0,
                        'unique_pulses': 0, 'level1_rate': 0, 'level2_rate': 0,
                        'total_match_rate': 0, 'dict_size': 0,
                        'compressed_size_MB': 0, 'compression_ratio': 0,
                        'avg_quant_step': 0, 'effective_tolerance': 0,
                        'vs_zlib_size': 0,
                        'mse_dict': float('inf'), 'mse_dict_per_qubit': {},
                        'max_abs_error_dict': float('inf'),
                        'max_abs_error_dict_per_qubit': {},
                        'psnr_dict': 0.0,
                        'mse_quant': float('inf'), 'mse_quant_per_qubit': {},
                        'max_abs_error_quant': float('inf'),
                        'max_abs_error_quant_per_qubit': {},
                        'psnr_quant': 0.0, 'n_samples': 0,
                        'compress_time_ms': 0, 'decompress_time_ms': 0,
                        'total_time_ms': 0,
                        'compress_time_ms_avg': 0,
                        'decompress_time_ms_avg': 0,
                        'total_time_ms_avg': 0,
                    }

        self.quantization_bits = orig_bits
        self.tolerance_factor = orig_factor

        # 输出详细表格
        bits_list = list(bits_range)
        for factor in tolerance_factors:
            print(f"\n{'─' * 130}")
            print(f"  Tolerance Factor = {factor}  (averaged over {NUM_REPEATS} runs)")
            print(f"{'─' * 130}")
            header = (f"{'Bits':>4} | {'Unique':>6} | {'L1 Match':>8} | {'L2 Match':>8} | "
                      f"{'Total%':>7} | {'Dict MB':>8} | {'Ratio%':>7} | "
                      f"{'vs Zlib':>8} | {'MSE_dict':>12} | {'MSE_quant':>12} | "
                      f"{'PSNR_q(dB)':>10} | {'MaxErr_q':>10} | {'Comp_avg(ms)':>12} | "
                      f"{'Decomp_avg(ms)':>14} | {'Total_avg(ms)':>13}")
            print(header)
            print("-" * len(header))
            for bits in bits_list:
                r = all_avg_results.get((bits, factor))
                if r is None:
                    continue
                mse_dict_str = f"{r['mse_dict']:.4e}" if r['mse_dict'] != float('inf') else "INF"
                mse_quant_str = f"{r['mse_quant']:.4e}" if r['mse_quant'] != float('inf') else "INF"
                psnr_quant_str = f"{r['psnr_quant']:.1f}" if r['psnr_quant'] != float('inf') else "INF"
                maxerr_quant_str = f"{r['max_abs_error_quant']:.4e}" if r['max_abs_error_quant'] != float('inf') else "INF"
                print(f"{r['bits']:>4} | {r['dict_size']:>6} | "
                      f"{r['level1_rate']:>6.1f}% | "
                      f"{r['level2_rate']:>6.1f}% | "
                      f"{r['total_match_rate']:>6.1f}% | "
                      f"{r['compressed_size_MB']:>8.4f} | "
                      f"{r['compression_ratio']:>6.1f}% | "
                      f"{r['vs_zlib_size']:>+7.1f}% | "
                      f"{mse_dict_str:>12} | "
                      f"{mse_quant_str:>12} | "
                      f"{psnr_quant_str:>10} | "
                      f"{maxerr_quant_str:>10} | "
                      f"{r['compress_time_ms_avg']:>12.2f} | "
                      f"{r['decompress_time_ms_avg']:>14.2f} | "
                      f"{r['total_time_ms_avg']:>13.2f}")
            print()

        # 综合对比表
        print(f"\n{'═' * 90}")
        print(f"  综合对比: 压缩率 (%) 随 bits 和 tolerance_factor 变化 (avg)")
        print(f"{'═' * 90}")
        comp_header = f"{'Bits':>4} |"
        for factor in tolerance_factors:
            comp_header += f" {'tf='+str(factor):>10} |"
        comp_header += f" {'Zlib':>7} |"
        if LZ4_AVAILABLE:
            comp_header += f" {'LZ4':>7} |"
        print(comp_header)
        print("-" * len(comp_header))
        for bits in bits_list:
            row = f"{bits:>4} |"
            for factor in tolerance_factors:
                r = all_avg_results.get((bits, factor))
                if r:
                    row += f" {r['compression_ratio']:>9.1f}% |"
                else:
                    row += f" {'N/A':>10} |"
            row += f" {zlib_ratio:>6.1f}% |"
            if LZ4_AVAILABLE:
                row += f" {lz4_ratio:>6.1f}% |"
            print(row)
        print()

        # 纯量化 MSE 综合对比表
        print(f"{'═' * 90}")
        print(f"  综合对比: 纯量化 MSE (MSE_quant) 随 bits 变化")
        print(f"{'═' * 90}")
        print(f"{'Bits':>4} | {'MSE_quant':>12} | {'PSNR_quant(dB)':>14} | {'MaxErr_quant':>12} | {'Quant Step':>12}")
        print("-" * 70)
        for bits in bits_list:
            pqm = pure_quant_mse.get(bits)
            if pqm:
                mse_str = f"{pqm['mse']:.4e}" if pqm['mse'] != float('inf') else "INF"
                psnr_str = f"{pqm['psnr']:.1f}" if pqm['psnr'] != float('inf') else "INF"
                maxerr_str = f"{pqm['max_abs_error']:.4e}" if pqm['max_abs_error'] != float('inf') else "INF"
                print(f"{bits:>4} | {mse_str:>12} | {psnr_str:>14} | {maxerr_str:>12} | {pqm['avg_quant_step']:>12.2e}")
        print()

        # 绘制敏感性分析图
        self._plot_sensitivity_analysis(all_avg_results, bits_list, tolerance_factors,
                                        orig_size_MB, size_zlib_MB, size_lz4_MB,
                                        zlib_ratio, lz4_ratio, pure_quant_mse)

        # 关键发现总结
        self._print_sensitivity_findings(all_avg_results, bits_list, tolerance_factors,
                                         size_zlib_MB, zlib_ratio, pure_quant_mse)

        return all_avg_results, all_raw_runs, pure_quant_mse

    # ========================================================================
    # [MODIFIED] 敏感性分析可视化
    # ========================================================================
    def _plot_sensitivity_analysis(self, all_results, bits_list, tolerance_factors,
                                    orig_size_MB, size_zlib_MB, size_lz4_MB,
                                    zlib_ratio, lz4_ratio, pure_quant_mse=None):
        n_factors = len(tolerance_factors)
        factor_colors = plt.cm.viridis(np.linspace(0.1, 0.9, n_factors))
        factor_markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']

        fig, axes = plt.subplots(2, 3, figsize=(22, 12))
        fig.suptitle(f'Quantization Bit Depth Sensitivity Analysis ({NUM_REPEATS} runs averaged)', fontsize=14, fontweight='bold')

        # 子图 1: 压缩率 vs bits
        ax = axes[0, 0]
        for i, factor in enumerate(tolerance_factors):
            ratios = []
            for bits in bits_list:
                r = all_results.get((bits, factor))
                ratios.append(r['compression_ratio'] if r else 0)
            ax.plot(bits_list, ratios, marker=factor_markers[i % len(factor_markers)],
                    color=factor_colors[i], linewidth=2, markersize=7, label=f'tf={factor}')
        ax.axhline(y=zlib_ratio, color='red', linestyle='--', linewidth=1.5, label=f'Zlib ({zlib_ratio:.1f}%)')
        if LZ4_AVAILABLE:
            ax.axhline(y=lz4_ratio, color='orange', linestyle='--', linewidth=1.5, label=f'LZ4 ({lz4_ratio:.1f}%)')
        ax.set_xlabel('Quantization Bits')
        ax.set_ylabel('Compression Ratio (%)')
        ax.set_title('Compression Ratio vs Bit Depth')
        ax.legend(fontsize=7, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(bits_list)

        # 子图 2: 字典大小 vs bits
        ax = axes[0, 1]
        for i, factor in enumerate(tolerance_factors):
            dict_sizes = []
            for bits in bits_list:
                r = all_results.get((bits, factor))
                dict_sizes.append(r['dict_size'] if r else 0)
            ax.plot(bits_list, dict_sizes, marker=factor_markers[i % len(factor_markers)],
                    color=factor_colors[i], linewidth=2, markersize=7, label=f'tf={factor}')
        ax.set_xlabel('Quantization Bits')
        ax.set_ylabel('Unique Pulses (Dictionary Size)')
        ax.set_title('Dictionary Size vs Bit Depth')
        ax.legend(fontsize=7, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(bits_list)

        # 子图 3: 匹配率 vs bits
        ax = axes[0, 2]
        for i, factor in enumerate(tolerance_factors):
            l1_rates = []
            l2_rates = []
            total_rates = []
            for bits in bits_list:
                r = all_results.get((bits, factor))
                l1_rates.append(r['level1_rate'] if r else 0)
                l2_rates.append(r['level2_rate'] if r else 0)
                total_rates.append(r['total_match_rate'] if r else 0)
            ax.plot(bits_list, total_rates, marker=factor_markers[i % len(factor_markers)],
                    color=factor_colors[i], linewidth=2, markersize=6, label=f'Total (tf={factor})')
            ax.fill_between(bits_list, l1_rates, total_rates, color=factor_colors[i], alpha=0.2)
        ax.set_xlabel('Quantization Bits')
        ax.set_ylabel('Match Rate (%)')
        ax.set_title('Match Rate vs Bit Depth (shaded = L2)')
        ax.legend(fontsize=6, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(bits_list)

        # 子图 4: 压缩后大小 vs bits
        ax = axes[1, 0]
        for i, factor in enumerate(tolerance_factors):
            sizes = []
            for bits in bits_list:
                r = all_results.get((bits, factor))
                sizes.append(r['compressed_size_MB'] if r else 0)
            ax.plot(bits_list, sizes, marker=factor_markers[i % len(factor_markers)],
                    color=factor_colors[i], linewidth=2, markersize=7, label=f'tf={factor}')
        ax.axhline(y=size_zlib_MB, color='red', linestyle='--', linewidth=1.5, label=f'Zlib ({size_zlib_MB:.4f} MB)')
        if LZ4_AVAILABLE:
            ax.axhline(y=size_lz4_MB, color='orange', linestyle='--', linewidth=1.5, label=f'LZ4 ({size_lz4_MB:.4f} MB)')
        ax.set_xlabel('Quantization Bits')
        ax.set_ylabel('Compressed Size (MB)')
        ax.set_title('Compressed Size vs Bit Depth')
        ax.legend(fontsize=7, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(bits_list)

        # 子图 5: MSE
        ax = axes[1, 1]
        for i, factor in enumerate(tolerance_factors):
            mse_vals = []
            for bits in bits_list:
                r = all_results.get((bits, factor))
                if r and r['mse_dict'] != float('inf'):
                    mse_vals.append(r['mse_dict'])
                else:
                    mse_vals.append(None)
            valid_bits = [b for b, m in zip(bits_list, mse_vals) if m is not None and m > 0]
            valid_mse = [m for m in mse_vals if m is not None and m > 0]
            if valid_bits:
                ax.semilogy(valid_bits, valid_mse, marker=factor_markers[i % len(factor_markers)],
                            color=factor_colors[i], linewidth=2, markersize=7,
                            label=f'MSE_dict tf={factor}', linestyle='--')
        if pure_quant_mse:
            quant_mse_vals = []
            quant_bits_vals = []
            for bits in bits_list:
                pqm = pure_quant_mse.get(bits)
                if pqm and pqm['mse'] > 0:
                    quant_mse_vals.append(pqm['mse'])
                    quant_bits_vals.append(bits)
            if quant_bits_vals:
                ax.semilogy(quant_bits_vals, quant_mse_vals, marker='*', color='black',
                            linewidth=3, markersize=10, label='MSE_quant (纯量化)', zorder=10)
        ax.set_xlabel('Quantization Bits')
        ax.set_ylabel('MSE (log scale)')
        ax.set_title('MSE: Dict Match (dashed) vs Pure Quant (solid)')
        ax.legend(fontsize=6, loc='best')
        ax.grid(True, alpha=0.3, which='both')
        ax.set_xticks(bits_list)

        # 子图 6: PSNR
        ax = axes[1, 2]
        if pure_quant_mse:
            psnr_vals = []
            psnr_bits = []
            for bits in bits_list:
                pqm = pure_quant_mse.get(bits)
                if pqm and pqm['psnr'] != float('inf'):
                    psnr_vals.append(pqm['psnr'])
                    psnr_bits.append(bits)
            if psnr_bits:
                ax.plot(psnr_bits, psnr_vals, marker='*', color='black',
                        linewidth=3, markersize=10, label='PSNR_quant (纯量化)', zorder=10)
        for i, factor in enumerate(tolerance_factors):
            psnr_vals = []
            for bits in bits_list:
                r = all_results.get((bits, factor))
                if r and r['psnr_dict'] != float('inf'):
                    psnr_vals.append(r['psnr_dict'])
                else:
                    psnr_vals.append(None)
            valid_bits = [b for b, p in zip(bits_list, psnr_vals) if p is not None]
            valid_psnr = [p for p in psnr_vals if p is not None]
            if valid_bits:
                ax.plot(valid_bits, valid_psnr, marker=factor_markers[i % len(factor_markers)],
                        color=factor_colors[i], linewidth=1.5, markersize=5,
                        label=f'PSNR_dict tf={factor}', linestyle='--')
        ax.set_xlabel('Quantization Bits')
        ax.set_ylabel('PSNR (dB)')
        ax.set_title('PSNR vs Bit Depth')
        ax.legend(fontsize=7, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(bits_list)

        plt.tight_layout()
        plt.savefig('quantization_sensitivity_analysis.png', dpi=150, bbox_inches='tight')
        print(f"[敏感性分析] 图表已保存: quantization_sensitivity_analysis.png")
        plt.show()

        # 额外图: 量化步长和有效容差
        fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
        fig2.suptitle('Quantization Step & Effective Tolerance vs Bit Depth', fontsize=13)
        ax = axes2[0]
        avg_steps = []
        for bits in bits_list:
            r = all_results.get(
                (bits, tolerance_factors[-1]))
            avg_steps.append(r['avg_quant_step'] if r else 0)
        ax.semilogy(bits_list, avg_steps, 'b-o', linewidth=2, markersize=7)
        ax.set_xlabel('Quantization Bits')
        ax.set_ylabel('Avg Quantization Step (log scale)')
        ax.set_title('Quantization Step vs Bit Depth')
        ax.grid(True, alpha=0.3, which='both')
        ax.set_xticks(bits_list)
        ax = axes2[1]
        for i, factor in enumerate(tolerance_factors):
            if factor == 0:
                continue
            eff_tols = []
            for bits in bits_list:
                r = all_results.get((bits, factor))
                eff_tols.append(r['effective_tolerance'] if r else 0)
            ax.semilogy(bits_list, eff_tols, marker=factor_markers[i % len(factor_markers)],
                        color=factor_colors[i], linewidth=2, markersize=7, label=f'tf={factor}')
        ax.set_xlabel('Quantization Bits')
        ax.set_ylabel('Effective Tolerance (log scale)')
        ax.set_title('Effective Tolerance = tf x quant_step')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, which='both')
        ax.set_xticks(bits_list)
        plt.tight_layout()
        plt.savefig('quantization_step_tolerance.png', dpi=150, bbox_inches='tight')
        print(f"[敏感性分析] 图表已保存: quantization_step_tolerance.png")
        plt.show()

        # 额外图: MSE_quant 与压缩率的权衡关系
        fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))
        fig3.suptitle('Pure Quantization MSE-Compression Trade-off & Per-Qubit Breakdown', fontsize=13)
        ax = axes3[0]
        for i, factor in enumerate(tolerance_factors):
            comp_ratios = []
            mse_vals = []
            for bits in bits_list:
                r = all_results.get((bits, factor))
                pqm = pure_quant_mse.get(bits) if pure_quant_mse else None
                if r and pqm and pqm['mse'] > 0:
                    comp_ratios.append(r['compression_ratio'])
                    mse_vals.append(pqm['mse'])
            if comp_ratios:
                ax.semilogy(comp_ratios, mse_vals, marker=factor_markers[i % len(factor_markers)],
                            color=factor_colors[i], linewidth=2, markersize=7, label=f'tf={factor}')
                for j, (cr, mv, b) in enumerate(zip(comp_ratios, mse_vals, bits_list)):
                    ax.annotate(f'{b}', (cr, mv), textcoords="offset points", xytext=(5, 5), fontsize=7, color=factor_colors[i])
        ax.set_xlabel('Compression Ratio (%)')
        ax.set_ylabel('MSE_quant (log scale)')
        ax.set_title('Pure Quantization MSE vs Compression Ratio')
        ax.legend(fontsize=8, loc='best')
        ax.grid(True, alpha=0.3, which='both')

        ax = axes3[1]
        all_qubits = set()
        if pure_quant_mse:
            for bits in bits_list:
                pqm = pure_quant_mse.get(bits)
                if pqm and pqm.get('mse_per_qubit'):
                    all_qubits.update(pqm['mse_per_qubit'].keys())
        all_qubits = sorted(all_qubits)
        qubit_colors = plt.cm.tab10(np.linspace(0, 1, max(len(all_qubits), 1)))
        for qi, qubit in enumerate(all_qubits):
            q_mse_vals = []
            q_bits_vals = []
            for bits in bits_list:
                pqm = pure_quant_mse.get(bits) if pure_quant_mse else None
                if pqm and pqm.get('mse_per_qubit') and qubit in pqm['mse_per_qubit']:
                    q_mse = pqm['mse_per_qubit'][qubit]
                    if q_mse > 0:
                        q_mse_vals.append(q_mse)
                        q_bits_vals.append(bits)
            if q_bits_vals:
                ax.semilogy(q_bits_vals, q_mse_vals, marker='o',
                            color=qubit_colors[qi % len(qubit_colors)],
                            linewidth=1.5, markersize=5, label=f'Qubit {qubit}')
        ax.set_xlabel('Quantization Bits')
        ax.set_ylabel('Per-Qubit MSE_quant (log scale)')
        ax.set_title('Per-Qubit Pure Quantization MSE Breakdown')
        ax.legend(fontsize=7, loc='best')
        ax.grid(True, alpha=0.3, which='both')
        ax.set_xticks(bits_list)
        plt.tight_layout()
        plt.savefig('mse_compression_tradeoff.png', dpi=150, bbox_inches='tight')
        print(f"[敏感性分析] 图表已保存: mse_compression_tradeoff.png")
        plt.show()

    # ========================================================================
    # [MODIFIED] 敏感性分析关键发现总结
    # ========================================================================
    def _print_sensitivity_findings(self, all_results, bits_list, tolerance_factors,
                                     size_zlib_MB, zlib_ratio, pure_quant_mse=None):
        print(f"\n{'═' * 100}")
        print(f"  关键发现总结 (Key Findings) - {NUM_REPEATS} runs averaged")
        print(f"{'═' * 100}")
        print(f"\n  0. 两种 MSE 指标说明:")
        print(f"  MSE_dict (字典匹配MSE): 编码→解码重建 vs 原始波形")
        print(f"  MSE_quant (纯量化MSE): 量化→反量化 vs 原始波形")

        target_factor = 1.0 if 1.0 in tolerance_factors else tolerance_factors[len(tolerance_factors) // 2]
        best_bits = None
        best_ratio = -1
        for bits in bits_list:
            r = all_results.get((bits, target_factor))
            if r and r['compression_ratio'] > best_ratio:
                best_ratio = r['compression_ratio']
                best_bits = bits
        if best_bits is not None:
            best_r = all_results[(best_bits, target_factor)]
            print(f"\n  1. 最佳量化位深度 (tf={target_factor}):")
            print(f"  bits={best_bits}, 压缩率={best_ratio:.1f}%, "
                  f"字典大小={best_r['dict_size']}, "
                  f"总匹配率={best_r['total_match_rate']:.1f}%")
            print(f"  MSE_dict={best_r['mse_dict']:.4e}, "
                  f"MSE_quant={best_r['mse_quant']:.4e}, "
                  f"PSNR_quant={best_r['psnr_quant']:.1f} dB")
            print(f"  Avg压缩时间={best_r['compress_time_ms_avg']:.2f} ms, "
                  f"Avg解压时间={best_r['decompress_time_ms_avg']:.2f} ms")

        if 0 in tolerance_factors and 1.0 in tolerance_factors:
            print(f"\n  2. 二级容差匹配的贡献 (tf=0 vs tf=1.0):")
            for bits in [8, 10, 12, 14, 16]:
                if bits not in bits_list:
                    continue
                r0 = all_results.get((bits, 0))
                r1 = all_results.get((bits, 1.0))
                if r0 and r1:
                    match_improvement = r1['total_match_rate'] - r0['total_match_rate']
                    ratio_improvement = r1['compression_ratio'] - r0['compression_ratio']
                    dict_reduction = r0['dict_size'] - r1['dict_size']
                    print(f"  bits={bits}: 匹配率提升 {match_improvement:+.1f}%, "
                          f"压缩率提升 {ratio_improvement:+.1f}%, "
                          f"字典缩减 {dict_reduction} 个脉冲")

        print(f"\n{'═' * 100}\n")

    # ========================================================================
    # [MODIFIED] process_qasm - 支持 LZ4 / Zlib / pulse_dict + 敏感性分析 + Excel导出
    # ========================================================================
    def process_qasm(self, qasm_source, source_type="string", compression='zlib',
                     storage_bandwidth_mbps=100, quantization_bits=None,
                     tolerance_factor=None, run_sensitivity=True):
        total_start_time = time.time()
        if quantization_bits is not None:
            self.quantization_bits = quantization_bits
            print(f"[运行时] 量化位深度设置为: {quantization_bits}")
        if tolerance_factor is not None:
            self.tolerance_factor = tolerance_factor
            print(f"[运行时] 容差因子设置为: {tolerance_factor}")
        if source_type == "file":
            if not os.path.exists(qasm_source):
                print(f"Error: QASM file '{qasm_source}' not found.")
                return {"error": "File not found"}
            with open(qasm_source, 'r') as f:
                qasm_str = f.read()
            print(f"Loaded QASM from file: {qasm_source}")
        else:
            qasm_str = qasm_source
            print("Using provided QASM string")
        print("\nQASM String:")
        print(qasm_str)
        print("\nConverting QASM to pulse waveforms...")
        pulse_results, sched = self.qasm_to_pulse_waveforms(qasm_str)
        if not pulse_results:
            print("Error: No pulse data generated")
            return {"error": "No pulse data generated"}
        print("Baseband envelope summary:")
        gate_pulses = pulse_results.get('gate_pulses', {})
        measurement_pulses = pulse_results.get('measurement_pulses', {})
        combined_pulses = pulse_results.get('combined_pulses', {})
        for qubit, data in gate_pulses.items():
            print(f"Qubit {qubit} gate pulse: length = {len(data)}")
        for qubit, data in measurement_pulses.items():
            print(f"Qubit {qubit} measurement pulse: length = {len(data)}")
        print("\nConverting envelope to real waveforms...")
        real_gate_waveforms = self.envelope_to_real_waveforms(gate_pulses)
        real_measurement_waveforms = self.envelope_to_real_waveforms(measurement_pulses)
        real_combined_waveforms = self.envelope_to_real_waveforms(combined_pulses)
        print("Real waveforms summary:")
        for qubit, data in real_gate_waveforms.items():
            print(f"Qubit {qubit}: length = {len(data)}")
        for qubit, data in real_measurement_waveforms.items():
            print(f"Qubit {qubit} measurement waveform: length = {len(data)}")
        total_end_time = time.time()
        total_execution_time = total_end_time - total_start_time
        print(f"\n=== Total Execution Time Summary ===")
        print(f"Total execution time: {total_execution_time:.2f} seconds")
        print("\nGenerating plots...")
        if self.include_measurement_pulses:
            self.plot_comparison(gate_pulses, real_gate_waveforms)
            self.plot_real_waveforms(real_combined_waveforms, " - Combined (Gates + Measurement)")
        else:
            self.plot_comparison(gate_pulses, real_gate_waveforms)
            self.plot_real_waveforms(real_gate_waveforms)
        self.analyze_real_waveforms(real_combined_waveforms)

        # 三方压缩对比 (重复 NUM_REPEATS 次)
        comp_result = self._analyze_compression_comparison(gate_pulses, sched)
        size_lz4_out, size_zlib_out, size_pd_out = comp_result[0], comp_result[1], comp_result[2]
        compression_avg_results = comp_result[3]
        compression_raw_runs = comp_result[4]

        # 敏感性分析 (重复 NUM_REPEATS 次)
        sensitivity_avg_results = None
        sensitivity_raw_runs = None
        pure_quant_mse = None          
        bits_list = list(range(8, 17))
        tolerance_factors_list = [0, 0.5, 1.0, 2.0]
        if run_sensitivity:
            sensitivity_avg_results, sensitivity_raw_runs, pure_quant_mse = \
                self._analyze_quantization_sensitivity(
                    gate_pulses, sched,
                    bits_range=range(8, 17),
                    tolerance_factors=[0, 0.5, 1.0, 2.0]
                )
            bits_list = list(range(8, 17))
            tolerance_factors_list = [0, 0.5, 1.0, 2.0]

        # ==================== 用户选择的压缩模式 ====================
        print("\n" + "=" * 50)
        print(f"Applying selected compression mode: {compression}")
        print("=" * 50)
        total_original = 0.0
        total_compressed = 0.0
        compress_time_ms = 0.0
        decompress_time_ms = 0.0
        pulse_dict_compressed_data = None
        orig_gate_bytes = sum(arr.nbytes for arr in gate_pulses.values())
        total_original += orig_gate_bytes
        orig_real_gate_bytes = sum(arr.nbytes for arr in real_gate_waveforms.values())
        total_original += orig_real_gate_bytes
        compress_start_time = time.perf_counter()
        if compression == 'pulse_dict':
            try:
                pulse_dict, instructions, total_lengths, _ = self._build_pulse_dictionary(gate_pulses, sched)
                encoded = self._encode_pulse_dict(pulse_dict, instructions, total_lengths)
                comp_gate_bytes = len(encoded)
                total_compressed += comp_gate_bytes
                pulse_dict_compressed_data = encoded
                compressed_real_gate, _, comp_real_gate_bytes = self._compress_pulse_dict_zlib(real_gate_waveforms, "real_gate_waveforms")
                total_compressed += comp_real_gate_bytes
                compress_end_time = time.perf_counter()
                compress_time_ms = (compress_end_time - compress_start_time) * 1000
                t0 = time.perf_counter()
                self._decode_pulse_dict(pulse_dict_compressed_data)
                self._decompress_pulse_dict_zlib(compressed_real_gate, "real_gate_waveforms", silent=True)
                t1 = time.perf_counter()
                decompress_time_ms = (t1 - t0) * 1000
                compressed_gate = pulse_dict_compressed_data
                compressed_meas = {}
                compressed_comb = compressed_gate
                compressed_real_meas = {}
                compressed_real_comb = compressed_real_gate
            except Exception as e:
                print(f"专用压缩失败: {e}，回退到 zlib 压缩")
                import traceback
                traceback.print_exc()
                compression = 'zlib'
                compress_start_time = time.perf_counter()
        elif compression == 'lz4':
            if not LZ4_AVAILABLE:
                print(f"LZ4 不可用，回退到 zlib 压缩")
                compression = 'zlib'
                compress_start_time = time.perf_counter()
            else:
                compressed_gate, _, comp_gate_bytes = self._compress_pulse_dict_lz4(gate_pulses, "gate_pulses")
                total_compressed += comp_gate_bytes
                compressed_real_gate, _, comp_real_gate_bytes = self._compress_pulse_dict_lz4(real_gate_waveforms, "real_gate_waveforms")
                total_compressed += comp_real_gate_bytes
                compress_end_time = time.perf_counter()
                compress_time_ms = (compress_end_time - compress_start_time) * 1000
                t0 = time.perf_counter()
                self._decompress_pulse_dict_lz4(compressed_gate, "gate_pulses", silent=True)
                self._decompress_pulse_dict_lz4(compressed_real_gate, "real_gate_waveforms", silent=True)
                t1 = time.perf_counter()
                decompress_time_ms = (t1 - t0) * 1000
                compressed_meas = {}
                compressed_comb = compressed_gate
                compressed_real_meas = {}
                compressed_real_comb = compressed_real_gate
        if compression == 'zlib':
            compressed_gate, _, comp_gate_bytes = self._compress_pulse_dict_zlib(gate_pulses, "gate_pulses")
            total_compressed += comp_gate_bytes
            compressed_real_gate, _, comp_real_gate_bytes = self._compress_pulse_dict_zlib(real_gate_waveforms, "real_gate_waveforms")
            total_compressed += comp_real_gate_bytes
            compress_end_time = time.perf_counter()
            compress_time_ms = (compress_end_time - compress_start_time) * 1000
            _, decompress_time_ms = self._decompress_pulse_dict_zlib(compressed_gate, "gate_pulses")
            compressed_meas = {}
            compressed_comb = compressed_gate
            compressed_real_meas = {}
            compressed_real_comb = compressed_real_gate

        overall_ratio = (1 - total_compressed / total_original) * 100 if total_original > 0 else 0
        print(f"\nFinal Stats for Storage (单位: MB / ms):")
        print(f"  Original Total: {total_original / 1024 / 1024:.4f} MB")
        print(f"  Compressed Total: {total_compressed / 1024 / 1024:.4f} MB")
        print(f"  Compression Ratio: {overall_ratio:.1f}%")
        print(f"  Compression Time: {compress_time_ms:.2f} ms")
        print(f"  Decompression Time: {decompress_time_ms:.2f} ms")
        storage_bandwidth = storage_bandwidth_mbps
        original_storage_time_ms = total_original / 1024 / 1024 / storage_bandwidth * 1000
        compressed_storage_time_ms = total_compressed / 1024 / 1024 / storage_bandwidth * 1000
        print(f"\n=== Time Efficiency (Simulated Bandwidth {storage_bandwidth_mbps} MB/s) ===")
        print(f"  Original Transfer Time: {original_storage_time_ms:.2f} ms")
        print(f"  Compressed Transfer Time: {compressed_storage_time_ms:.2f} ms")
        net_saving_ms = (original_storage_time_ms - compressed_storage_time_ms) - (compress_time_ms + decompress_time_ms)
        if net_saving_ms > 0:
            print(f"  Net Time Saved: {net_saving_ms:.2f} ms")
        else:
            print(f"  Net Time Cost: {abs(net_saving_ms):.2f} ms")
        gate_pulses_out = compressed_gate
        measurement_pulses_out = compressed_meas
        combined_pulses_out = compressed_comb
        real_gate_waveforms_out = compressed_real_gate
        real_measurement_waveforms_out = compressed_real_meas
        real_combined_waveforms_out = compressed_real_comb
        del pulse_results
        gc.collect()
        total_execution_time = time.time() - total_start_time

        # ====================================================================
        # [NEW] 导出 {NUM_REPEATS} 次实验平均值到 Excel
        # ====================================================================
        orig_size = sum(arr.nbytes for arr in gate_pulses.values())
        size_zlib_mb_for_export = size_zlib_out / 1024 / 1024 if isinstance(size_zlib_out, (int, float)) else 0
        size_lz4_mb_for_export = size_lz4_out / 1024 / 1024 if isinstance(size_lz4_out, (int, float)) else 0
        zlib_ratio_for_export = (1 - size_zlib_out / orig_size) * 100 if orig_size > 0 and isinstance(size_zlib_out, (int, float)) else 0
        lz4_ratio_for_export = (1 - size_lz4_out / orig_size) * 100 if orig_size > 0 and isinstance(size_lz4_out, (int, float)) else 0

        if sensitivity_avg_results is not None:
            excel_path = export_results_to_excel(
                sensitivity_avg_results=sensitivity_avg_results,
                compression_avg_results=compression_avg_results,
                pure_quant_mse=pure_quant_mse,
                bits_list=bits_list,
                tolerance_factors=tolerance_factors_list,
                orig_size_MB=orig_size / 1024 / 1024,
                size_zlib_MB=size_zlib_mb_for_export,
                size_lz4_MB=size_lz4_mb_for_export,
                zlib_ratio=zlib_ratio_for_export,
                lz4_ratio=lz4_ratio_for_export,
                all_sensitivity_raw_runs=sensitivity_raw_runs,
                all_compression_raw_runs=compression_raw_runs,
                filename=f"experiment_results_{NUM_REPEATS}runs_averaged.xlsx"
            )
        else:
            excel_path = None

        result_dict = {
            "gate_pulses": gate_pulses_out,
            "measurement_pulses": measurement_pulses_out,
            "combined_pulses": combined_pulses_out,
            "real_gate_waveforms": real_gate_waveforms_out,
            "real_measurement_waveforms": real_measurement_waveforms_out,
            "real_combined_waveforms": real_combined_waveforms_out,
            "execution_time": total_execution_time,
            "num_qubits": len(gate_pulses_out) if gate_pulses_out else 0,
            "qubit_mapping": self.qubit_mapping,
            "include_measurement": self.include_measurement_pulses,
            "compression_stats": {
                "original_total_MB": total_original / 1024 / 1024,
                "compressed_total_MB": total_compressed / 1024 / 1024,
                "compression_ratio_percent": overall_ratio,
                "compress_time_ms": compress_time_ms,
                "decompress_time_ms": decompress_time_ms,
                "original_storage_time_ms": original_storage_time_ms,
                "compressed_storage_time_ms": compressed_storage_time_ms,
                "net_saving_ms": net_saving_ms,
            },
            "sensitivity_results": sensitivity_avg_results,
            "excel_path": excel_path,
        }
        if compression == 'pulse_dict' and pulse_dict_compressed_data is not None:
            result_dict["gate_pulses_pulse_dict"] = pulse_dict_compressed_data
        return result_dict

def monitor_script_execution():
    start_time = time.time()
    try:
        qasm_str = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[5];
        // ---------- 正向随机序列 (5层) ----------
        // 层 1 (偶对 CNOT)
        rx(pi/2) q[0]; ry(-pi/2) q[1]; rz(pi/2) q[2]; rx(-pi/2) q[3]; ry(pi/2) q[4];
        cx q[0], q[1]; cx q[2], q[3];
        // 层 2 (奇对 CNOT)
        ry(pi/3) q[0]; rz(-pi/4) q[1]; rx(pi/5) q[2]; ry(-pi/6) q[3]; rz(pi/7) q[4];
        cx q[1], q[2]; cx q[3], q[4];
        // 层 3 (偶对 CNOT)
        rx(-pi/3) q[0]; ry(pi/4) q[1]; rz(-pi/5) q[2]; rx(pi/6) q[3]; ry(-pi/7) q[4];
        cx q[0], q[1]; cx q[2], q[3];
        // 层 4 (奇对 CNOT)
        rz(pi/8) q[0]; rx(-pi/9) q[1]; ry(pi/10) q[2]; rz(-pi/11) q[3]; rx(pi/12) q[4];
        cx q[1], q[2]; cx q[3], q[4];
        // 层 5 (偶对 CNOT)
        ry(-pi/8) q[0]; rz(pi/9) q[1]; rx(-pi/10) q[2]; ry(pi/11) q[3]; rz(-pi/12) q[4];
        cx q[0], q[1]; cx q[2], q[3];
        """
        print("Running with example QASM circuit (5-qubit random circuit)...")
        converter = QasmToPulseConverter(
            quantization_bits=12,
            tolerance_factor=1.0
        )
        result = converter.process_qasm(qasm_str, source_type="string",
                                        compression='pulse_dict',
                                        run_sensitivity=True)
        if "error" in result:
            print(f"Error: {result['error']}")
            return {"start_time": start_time}
        print(f"\nProcessing completed successfully!")
        print(f"Processed {result['num_qubits']} qubits in {result['execution_time']:.2f} seconds")
        if result.get('excel_path'):
            print(f"Excel results saved to: {result['excel_path']}")
        return {"start_time": start_time}
    except Exception as e:
        print(f"Error during execution: {e}")
        import traceback
        traceback.print_exc()
        return {"start_time": start_time}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert QASM quantum circuits to pulse waveforms")
    parser.add_argument("qasm_input", nargs="?", help="QASM string or file path")
    parser.add_argument("-f", "--file", action="store_true", help="Treat input as file path (default is string)")
    parser.add_argument("-e", "--example", action="store_true", help="Run with example QASM circuit")
    parser.add_argument("-m", "--mapping", type=str, help="Qubit mapping as string, e.g., '0:36,1:51,2:50'")
    parser.add_argument("-a", "--auto-connect", action="store_true", default=True, help="Automatically find connected qubits (default: True)")
    parser.add_argument("--include-measurement", action="store_true", default=False, help="Include measurement pulses in output (default: False)")
    parser.add_argument("--compression", type=str, default='zlib', choices=['zlib', 'lz4', 'pulse_dict'],
                        help="Compression method: zlib (generic), lz4 (fast), or pulse_dict (quantum-specific)")
    parser.add_argument("-b", "--quantization-bits", type=int, default=12,
                        help="Quantization bit depth for pulse matching (default: 12).")
    parser.add_argument("-t", "--tolerance-factor", type=float, default=1.0,
                        help="Tolerance factor for level-2 matching (default: 1.0).")
    parser.add_argument("--sensitivity", action="store_true", default=False,
                        help="Run quantization bit depth sensitivity analysis (bits 8~16)")
    parser.add_argument("--no-sensitivity", action="store_true", default=False,
                        help="Skip sensitivity analysis (faster execution)")
    parser.add_argument("--mqtbench", type=str, dest="mqtbench_algo",
                        help="使用 MQTbench 线路，指定算法名称")
    parser.add_argument("--bench-qubits", type=int, help="MQTbench 线路的量子比特数")
    parser.add_argument("--bench-level", type=int, default=0, help="MQTbench 线路级别 (默认: 0)")
    args = parser.parse_args()
    qubit_mapping = None
    if args.mapping:
        try:
            qubit_mapping = {}
            pairs = args.mapping.split(',')
            for pair in pairs:
                logical, physical = pair.split(':')
                qubit_mapping[int(logical)] = int(physical)
            print(f"Using custom qubit mapping: {qubit_mapping}")
        except Exception as e:
            print(f"Error parsing qubit mapping: {e}")
            sys.exit(1)
    if args.compression == 'lz4' and not LZ4_AVAILABLE:
        print(f"[ERROR] LZ4 compression requested but lz4 library not installed.")
        print(f" Install with: pip install lz4")
        print(f" Falling back to zlib.")
        args.compression = 'zlib'
    run_sensitivity = True
    if args.no_sensitivity:
        run_sensitivity = False
    if args.sensitivity:
        run_sensitivity = True
    converter = QasmToPulseConverter(
        qubit_mapping=qubit_mapping,
        auto_connect=args.auto_connect,
        include_measurement_pulses=args.include_measurement,
        quantization_bits=args.quantization_bits,
        tolerance_factor=args.tolerance_factor
    )
    if args.mqtbench_algo and args.bench_qubits:
        print("\n" + "=" * 60)
        print("[模式] MQTbench 智能路由模式")
        print(f"[模式] 算法: {args.mqtbench_algo}")
        print(f"[模式] 量子比特数: {args.bench_qubits}")
        print(f"[模式] 级别: {args.bench_level}")
        print("=" * 60)
        qasm_str = get_mqtbench_qasm(args.mqtbench_algo, args.bench_qubits, args.bench_level)
        if qasm_str:
            result = converter.process_qasm(qasm_str, source_type="string",
                                            compression=args.compression,
                                            run_sensitivity=run_sensitivity)
        else:
            print("\n[错误] 无法获取 MQTbench 线路。")
            sys.exit(1)
        if "error" in result:
            print(f"Error: {result['error']}")
            sys.exit(1)
        print(f"\nProcessing completed successfully!")
        print(f"Processed {result['num_qubits']} qubits in {result['execution_time']:.2f} seconds")
        sys.exit(0)
    if args.example:
        example_qasm = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        creg c[2];
        h q[0];
        cx q[0], q[1];
        measure q -> c;
        """
        print("Running with example QASM circuit...")
        result = converter.process_qasm(example_qasm, source_type="string",
                                        compression=args.compression,
                                        run_sensitivity=run_sensitivity)
    elif args.qasm_input:
        source_type = "file" if args.file else "string"
        result = converter.process_qasm(args.qasm_input, source_type=source_type,
                                        compression=args.compression,
                                        run_sensitivity=run_sensitivity)
    else:
        parser.print_help()
        print("\nNo input provided. Running with example QASM circuit...")
        example_qasm = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[3];
        creg c[3];
        h q[0];
        h q[1];
        x q[2];
        measure q -> c;
        """
        result = converter.process_qasm(example_qasm, source_type="string",
                                        compression=args.compression,
                                        run_sensitivity=run_sensitivity)
        sys.exit()
    if "error" in result:
        print(f"Error: {result['error']}")
        sys.exit(1)
    print(f"\nProcessing completed successfully!")
    print(f"Processed {result['num_qubits']} qubits in {result['execution_time']:.2f} seconds")
    print(f"Qubit mapping used: {result.get('qubit_mapping', 'N/A')}")
    print(f"Included measurement pulses: {result.get('include_measurement', False)}")
    if result.get('excel_path'):
        print(f"Excel results saved to: {result['excel_path']}")
    sys.exit(0)

def generate_pulses_from_qasm(qasm_input, is_file=False, qubit_mapping=None, auto_connect=True,
                               include_measurement_pulses=False, compression='zlib',
                               quantization_bits=12, tolerance_factor=1.0,
                               run_sensitivity=False):
    converter = QasmToPulseConverter(
        qubit_mapping=qubit_mapping, auto_connect=auto_connect,
        include_measurement_pulses=include_measurement_pulses,
        quantization_bits=quantization_bits, tolerance_factor=tolerance_factor
    )
    source_type = "file" if is_file else "string"
    return converter.process_qasm(qasm_input, source_type=source_type,
                                  compression=compression,
                                  run_sensitivity=run_sensitivity)

if __name__ == "__main__":
    final_result = monitor_script_execution()
    script_total_time = time.time() - final_result.get("start_time", time.time())
    print(f"\nScript Execution Completed!")
