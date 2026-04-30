"""
SPMF Runner module.

Executes SPMF algorithms for validation and experiments.
"""

import os
import subprocess
import tempfile
import time
import re
from typing import Dict, FrozenSet, List, Optional, Set, Tuple
from pathlib import Path

# Cap on how many HUI lines we are willing to scan from a single HUI-Miner
# output file before declaring the result ``capped``. Above this, we stop
# matching against ground truth (recall is already determined or unrecoverable)
# but keep counting lines up to a hard ceiling so we still report a useful
# lower bound on ``num_huis``. Prevents Python-side OOM on dense, low-δ runs
# that produce 10M+ HUIs.
_HUIM_STREAM_LINE_CAP = 1_000_000

# Hard cap on the SPMF output file size (bytes). HUI-Miner with a too-low δ
# can write tens of GB to /tmp before Python ever sees the file, filling the
# user's disk. We poll the file size while SPMF is running and kill the JVM
# once this ceiling is hit. 256 MB is enough to detect a degenerate run while
# still preserving disk space.
_HUIM_DISK_CAP_BYTES = 256 * 1024 * 1024


class SPMFRunner:
    """
    Runs SPMF algorithms for FIM and HUIM validation.
    
    Requires SPMF library (spmf.jar) to be installed.
    Download from: https://www.philippe-fournier-viger.com/spmf/
    """
    
    # Algorithm mappings
    FIM_ALGORITHMS = {
        "fpgrowth": "FPGrowth_itemsets",
        "eclat": "Eclat",
        "apriori": "Apriori"
    }
    
    HUIM_ALGORITHMS = {
        "hui_miner": "HUI-Miner",
        "fhm": "FHM"
    }
    
    def __init__(self, spmf_jar_path: str):
        """
        Initialize SPMF runner.
        
        Args:
            spmf_jar_path: Path to spmf.jar
        """
        if not os.path.exists(spmf_jar_path):
            raise FileNotFoundError(f"SPMF jar not found: {spmf_jar_path}")
        
        self.spmf_jar = spmf_jar_path
    
    def run_fim(
        self,
        dataset_path: str,
        min_support: float,
        algorithm: str = "fpgrowth",
        output_path: Optional[str] = None
    ) -> Dict:
        """
        Run FIM algorithm on dataset.
        
        Args:
            dataset_path: Path to dataset file
            min_support: Minimum support threshold (0-1)
            algorithm: Algorithm name (fpgrowth, eclat, apriori)
            output_path: Path for output file (auto-generated if None)
        
        Returns:
            Result dictionary with patterns and statistics
        """
        if algorithm not in self.FIM_ALGORITHMS:
            raise ValueError(f"Unknown FIM algorithm: {algorithm}")
        
        algo_name = self.FIM_ALGORITHMS[algorithm]

        # Ensure absolute paths for SPMF (it requires absolute paths)
        dataset_path = os.path.abspath(dataset_path)

        # Generate output path if not provided
        cleanup_output = output_path is None
        if output_path is None:
            with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as tmp:
                output_path = tmp.name
        output_path = os.path.abspath(output_path)

        # Convert support to percentage for SPMF
        support_percent = int(min_support * 100)

        # Build command
        cmd = [
            "java", "-jar", os.path.abspath(self.spmf_jar),
            "run", algo_name,
            dataset_path, output_path,
            str(support_percent) + "%"
        ]
        
        try:
            # Run SPMF
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300  # 5 minute timeout
            )
            
            if result.returncode != 0:
                return {
                    "success": False,
                    "error": result.stderr,
                    "patterns": [],
                    "num_patterns": 0
                }
            
            # Parse output
            patterns = self._parse_fim_output(output_path)
            
            # Extract runtime from SPMF output
            runtime = self._extract_runtime(result.stdout)
            
            return {
                "success": True,
                "patterns": patterns,
                "num_patterns": len(patterns),
                "runtime_ms": runtime,
                "output_path": output_path
            }
            
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": "Timeout after 300 seconds",
                "patterns": [],
                "num_patterns": 0
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "patterns": [],
                "num_patterns": 0
            }
        finally:
            if cleanup_output and os.path.exists(output_path):
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
    
    def run_huim(
        self,
        dataset_path: str,
        min_utility: int,
        algorithm: str = "hui_miner",
        output_path: Optional[str] = None
    ) -> Dict:
        """
        Run HUIM algorithm on dataset.
        
        Args:
            dataset_path: Path to dataset file
            min_utility: Minimum utility threshold
            algorithm: Algorithm name (hui_miner, fhm)
            output_path: Path for output file
        
        Returns:
            Result dictionary with HUIs and statistics
        """
        if algorithm not in self.HUIM_ALGORITHMS:
            raise ValueError(f"Unknown HUIM algorithm: {algorithm}")
        
        algo_name = self.HUIM_ALGORITHMS[algorithm]

        # Ensure absolute paths for SPMF (it requires absolute paths)
        dataset_path = os.path.abspath(dataset_path)

        cleanup_output = output_path is None
        if output_path is None:
            with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as tmp:
                output_path = tmp.name
        output_path = os.path.abspath(output_path)

        cmd = [
            "java", "-Xmx2g", "-jar", os.path.abspath(self.spmf_jar),
            "run", algo_name,
            dataset_path, output_path,
            str(min_utility)
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=900
            )

            if result.returncode != 0:
                return {
                    "success": False,
                    "error": (result.stderr or result.stdout or "").strip()[:500],
                    "huis": [],
                    "num_huis": 0
                }
            
            # Parse output
            huis = self._parse_huim_output(output_path)
            runtime = self._extract_runtime(result.stdout)
            
            return {
                "success": True,
                "huis": huis,
                "num_huis": len(huis),
                "runtime_ms": runtime,
                "output_path": output_path
            }
            
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": "Timeout after 300 seconds",
                "huis": [],
                "num_huis": 0
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "huis": [],
                "num_huis": 0
            }
        finally:
            if cleanup_output and os.path.exists(output_path):
                try:
                    os.unlink(output_path)
                except OSError:
                    pass
    
    def _parse_fim_output(self, output_path: str) -> List[Dict]:
        """Parse FIM output file."""
        patterns = []
        
        if not os.path.exists(output_path):
            return patterns
        
        with open(output_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                # Format: "item1 item2 ... #SUP: support"
                if '#SUP:' in line:
                    parts = line.split('#SUP:')
                    items_str = parts[0].strip()
                    support_str = parts[1].strip()
                    
                    items = [int(x) for x in items_str.split() if x.isdigit()]
                    try:
                        support = int(support_str)
                    except ValueError:
                        support = 0
                    
                    patterns.append({
                        "itemset": items,
                        "support": support
                    })
        
        return patterns
    
    def run_huim_streaming(
        self,
        dataset_path: str,
        min_utility: int,
        ground_truth_itemsets: List[FrozenSet[int]],
        algorithm: str = "hui_miner",
        heap: str = "2g",
        timeout_s: int = 300,
        line_cap: int = _HUIM_STREAM_LINE_CAP,
    ) -> Dict:
        """
        HUIM mining with **streaming** ground-truth matching.

        Unlike ``run_huim`` (which materialises every mined HUI as a Python
        dict), this scans the SPMF output line-by-line and only retains
        information for itemsets present in ``ground_truth_itemsets``. On
        dense data with low δ, HUI-Miner can return 10M+ HUIs — loading them
        all into memory blows up the Python process. This method has bounded
        memory: O(|ground_truth|) regardless of dataset size.

        Args:
            dataset_path: SPMF HUIM-format .dat file
            min_utility: δ threshold passed to HUI-Miner
            ground_truth_itemsets: planted HUIs to look for (frozensets)
            algorithm: one of ``HUIM_ALGORITHMS`` keys
            heap: ``-Xmx`` value for the Java subprocess
            timeout_s: hard wall-clock cap before subprocess.TimeoutExpired
            line_cap: stop *matching* once this many #UTIL lines are seen
                (still counts further lines until 2× cap, then bails)

        Returns dict with keys:
            success, error, num_huis, recall, details, capped, runtime_ms
        """
        if algorithm not in self.HUIM_ALGORITHMS:
            return {
                "success": False,
                "error": f"Unknown HUIM algorithm: {algorithm}",
                "num_huis": 0,
                "recall": 0.0,
                "details": [],
                "capped": False,
            }

        algo_name = self.HUIM_ALGORITHMS[algorithm]
        dataset_path = os.path.abspath(dataset_path)
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            output_path = tmp.name

        cmd = [
            "java", f"-Xmx{heap}", "-jar", os.path.abspath(self.spmf_jar),
            "run", algo_name,
            dataset_path, output_path,
            str(int(min_utility)),
        ]

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            start_time = time.time()
            stdout_chunks: List[str] = []
            stderr_chunks: List[str] = []
            capped_by_disk = False

            while True:
                if proc.poll() is not None:
                    break

                if time.time() - start_time > timeout_s:
                    proc.kill()
                    stdout, stderr = proc.communicate()
                    stdout_chunks.append(stdout or "")
                    stderr_chunks.append(stderr or "")
                    return {
                        "success": False,
                        "error": f"SPMF timeout after {timeout_s}s "
                                 f"(δ={int(min_utility)} likely too low)",
                        "num_huis": 0,
                        "recall": 0.0,
                        "details": [],
                        "capped": False,
                    }

                if os.path.exists(output_path):
                    try:
                        if os.path.getsize(output_path) > _HUIM_DISK_CAP_BYTES:
                            capped_by_disk = True
                            proc.kill()
                            stdout, stderr = proc.communicate()
                            stdout_chunks.append(stdout or "")
                            stderr_chunks.append(stderr or "")
                            return {
                                "success": False,
                                "error": (
                                    f"SPMF output exceeded disk cap of "
                                    f"{_HUIM_DISK_CAP_BYTES // (1024 * 1024)} MB "
                                    f"while mining HUIM (δ={int(min_utility)})."
                                ),
                                "num_huis": 0,
                                "recall": 0.0,
                                "details": [],
                                "capped": True,
                            }
                    except OSError:
                        pass

                time.sleep(0.2)

            stdout, stderr = proc.communicate()
            stdout_chunks.append(stdout or "")
            stderr_chunks.append(stderr or "")

            stdout_text = "".join(stdout_chunks)
            stderr_text = "".join(stderr_chunks)

            if proc.returncode != 0:
                err = (stderr_text or stdout_text or "").strip()[:500]
                return {
                    "success": False,
                    "error": err or ("SPMF run failed" if not capped_by_disk else "SPMF run aborted after disk cap"),
                    "num_huis": 0,
                    "recall": 0.0,
                    "details": [],
                    "capped": capped_by_disk,
                }

            runtime_ms = self._extract_runtime(stdout_text)

            # Stream-scan the output file
            target: Set[FrozenSet[int]] = set(ground_truth_itemsets)
            found: Dict[FrozenSet[int], int] = {}    # itemset → mined utility
            num_huis = 0
            capped = False
            hard_cap = line_cap * 2

            if os.path.exists(output_path):
                with open(output_path, "r") as f:
                    for line in f:
                        if "#UTIL:" not in line:
                            continue
                        num_huis += 1
                        if num_huis > hard_cap:
                            capped = True
                            break
                        if num_huis > line_cap:
                            capped = True
                            continue   # keep counting, stop matching
                        if not target or len(found) == len(target):
                            continue
                        head, _, tail = line.partition("#UTIL:")
                        head = head.strip()
                        if not head:
                            continue
                        try:
                            items = frozenset(int(x) for x in head.split())
                        except ValueError:
                            continue
                        if items in target and items not in found:
                            try:
                                found[items] = int(tail.strip())
                            except ValueError:
                                found[items] = 0

            details = []
            for gt in ground_truth_itemsets:
                detail = {"itemset": sorted(gt), "found": gt in found}
                if gt in found:
                    detail["mined_utility"] = found[gt]
                details.append(detail)

            recall = (
                len(found) / len(ground_truth_itemsets)
                if ground_truth_itemsets else 0.0
            )

            return {
                "success": True,
                "num_huis": num_huis,
                "recall": recall,
                "details": details,
                "capped": capped,
                "runtime_ms": runtime_ms,
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "num_huis": 0,
                "recall": 0.0,
                "details": [],
                "capped": False,
            }
        finally:
            if os.path.exists(output_path):
                try:
                    os.unlink(output_path)
                except OSError:
                    pass

    def _parse_huim_output(self, output_path: str) -> List[Dict]:
        """Parse HUIM output file."""
        huis = []
        
        if not os.path.exists(output_path):
            return huis
        
        with open(output_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                # Format: "item1 item2 ... #UTIL: utility"
                if '#UTIL:' in line:
                    parts = line.split('#UTIL:')
                    items_str = parts[0].strip()
                    utility_str = parts[1].strip()
                    
                    items = [int(x) for x in items_str.split() if x.isdigit()]
                    try:
                        utility = int(utility_str)
                    except ValueError:
                        utility = 0
                    
                    huis.append({
                        "itemset": items,
                        "utility": utility
                    })
        
        return huis
    
    def _extract_runtime(self, output: str) -> Optional[float]:
        """Extract runtime from SPMF output."""
        # SPMF typically outputs: "Total time ~ X ms"
        match = re.search(r'Total time\s*~?\s*(\d+(?:\.\d+)?)\s*ms', output)
        if match:
            return float(match.group(1))
        
        # Alternative format
        match = re.search(r'Time:\s*(\d+(?:\.\d+)?)\s*ms', output)
        if match:
            return float(match.group(1))
        
        return None
    
    def compute_recall(
        self,
        mined_patterns: List[Dict],
        ground_truth: List[Dict],
        is_huim: bool = False
    ) -> Tuple[float, List[Dict]]:
        """
        Compute recall of ground-truth patterns.
        
        Args:
            mined_patterns: Patterns found by mining algorithm
            ground_truth: Ground-truth patterns to find
            is_huim: Whether this is HUIM (affects key names)
        
        Returns:
            Tuple of (recall, pattern_details)
        """
        # Build lookup: frozenset -> full mined pattern dict (for support retrieval)
        mined_lookup = {frozenset(p["itemset"]): p for p in mined_patterns}

        found = 0
        details = []

        for gt in ground_truth:
            gt_set = frozenset(gt["itemset"])
            mined = mined_lookup.get(gt_set)
            is_found = mined is not None

            if is_found:
                found += 1

            detail = {
                "itemset": gt["itemset"],
                "found": is_found
            }

            if is_huim:
                detail["target_utility"] = gt.get("target_utility", 0)
                if mined:
                    detail["mined_utility"] = mined.get("utility", 0)
            else:
                target_support = gt.get("target_support", 0)
                detail["target_support"] = target_support
                if mined:
                    mined_support = mined.get("support", 0)
                    detail["mined_support"] = mined_support
                    detail["support_error"] = abs(mined_support - target_support)
                    detail["support_accuracy_pass"] = detail["support_error"] < 0.05
                else:
                    detail["mined_support"] = 0.0
                    detail["support_error"] = target_support
                    detail["support_accuracy_pass"] = False

            details.append(detail)

        recall = found / len(ground_truth) if ground_truth else 0

        return recall, details


def check_spmf_available(spmf_path: str) -> bool:
    """Check if SPMF is available and working."""
    if not os.path.exists(spmf_path):
        return False
    
    # Just check if file exists and is a valid jar
    # Don't run without arguments as it opens GUI
    try:
        # Check if java is available
        result = subprocess.run(
            ["java", "-version"],
            capture_output=True,
            text=True,
            timeout=10
        )
        return result.returncode == 0
    except:
        return False
