"""
SPMF Runner module.

Executes SPMF algorithms for validation and experiments.
"""

import os
import subprocess
import tempfile
import re
from typing import Dict, List, Optional, Tuple
from pathlib import Path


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
        if output_path is None:
            output_path = tempfile.mktemp(suffix='.txt')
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

        if output_path is None:
            output_path = tempfile.mktemp(suffix='.txt')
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
