"""
LLM Client module supporting multiple providers.

Supports OpenAI, DeepSeek, and Google Gemini APIs.
"""

import json
import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
import time

from .config import LLMProvider, APIKeysConfig


class LLMClientBase(ABC):
    """Base class for LLM clients."""
    
    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 2000) -> str:
        """Generate text from prompt."""
        pass
    
    @abstractmethod
    def generate_json(self, prompt: str, max_tokens: int = 2000) -> Dict:
        """Generate JSON output from prompt."""
        pass


class OpenAIClient(LLMClientBase):
    """OpenAI API client (also compatible with DeepSeek)."""
    
    def __init__(self, api_key: str, base_url: str, model: str):
        """Initialise the OpenAI-compatible client.

        Args:
            api_key: Provider API key.
            base_url: Base URL for the API endpoint (trailing slash is stripped).
            model: Model identifier string (e.g. ``"gpt-4o"``).

        Raises:
            ImportError: If the ``openai`` package is not installed.
        """
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.model = model

        # Import here to avoid hard dependency
        try:
            import openai
            self.client = openai.OpenAI(
                api_key=api_key,
                base_url=base_url
            )
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")
    
    def generate(self, prompt: str, max_tokens: int = 2000) -> str:
        """Generate text from prompt."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that generates structured data."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=max_tokens,
            temperature=0.7
        )
        return response.choices[0].message.content
    
    def generate_json(self, prompt: str, max_tokens: int = 2000) -> Dict:
        """Generate JSON output from prompt."""
        # Add JSON instruction to prompt
        json_prompt = f"{prompt}\n\nIMPORTANT: Return ONLY valid JSON, no markdown code blocks or extra text."
        
        response = self.generate(json_prompt, max_tokens)
        
        # Clean response
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        if response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]
        response = response.strip()
        
        try:
            return json.loads(response)
        except json.JSONDecodeError as e:
            # Try to extract JSON from response
            import re
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except:
                    pass
            raise ValueError(f"Failed to parse JSON from LLM response: {e}\nResponse: {response[:500]}")


class GeminiClient(LLMClientBase):
    """Google Gemini API client."""
    
    def __init__(self, api_key: str, model: str):
        """Initialise the Gemini client.

        Args:
            api_key: Google AI Studio API key.
            model: Gemini model name (e.g. ``"gemini-pro"``).

        Raises:
            ImportError: If the ``google-generativeai`` package is not installed.
        """
        self.api_key = api_key
        self.model = model

        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            self.client = genai.GenerativeModel(model)
        except ImportError:
            raise ImportError("google-generativeai package required. Install with: pip install google-generativeai")
    
    def generate(self, prompt: str, max_tokens: int = 2000) -> str:
        """Generate text from prompt."""
        response = self.client.generate_content(
            prompt,
            generation_config={
                "max_output_tokens": max_tokens,
                "temperature": 0.7
            }
        )
        return response.text
    
    def generate_json(self, prompt: str, max_tokens: int = 2000) -> Dict:
        """Generate JSON output from prompt."""
        json_prompt = f"{prompt}\n\nIMPORTANT: Return ONLY valid JSON, no markdown code blocks or extra text."
        
        response = self.generate(json_prompt, max_tokens)
        
        # Clean response
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        if response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]
        response = response.strip()
        
        try:
            return json.loads(response)
        except json.JSONDecodeError as e:
            import re
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except:
                    pass
            raise ValueError(f"Failed to parse JSON from LLM response: {e}\nResponse: {response[:500]}")


class MockLLMClient(LLMClientBase):
    """Mock LLM client for testing without API calls."""
    
    def __init__(self, domain: str = "grocery_store"):
        """Initialise the mock client with a fixed domain vocabulary.

        Args:
            domain: Domain name used to select item templates
                (e.g. ``"grocery_store"``).
        """
        self.domain = domain
        self._item_templates = self._get_item_templates()
    
    def _get_item_templates(self) -> Dict[str, List[str]]:
        """Get domain-specific item templates."""
        templates = {
            "grocery_store": {
                "items": [
                    "bread", "milk", "eggs", "butter", "cheese", "yogurt", "apple", "banana",
                    "orange", "chicken", "beef", "pork", "fish", "rice", "pasta", "flour",
                    "sugar", "salt", "pepper", "olive_oil", "vegetable_oil", "tomato", "potato",
                    "onion", "garlic", "carrot", "lettuce", "cucumber", "bell_pepper", "mushroom",
                    "coffee", "tea", "juice", "water", "soda", "beer", "wine", "cereal",
                    "oatmeal", "crackers", "cookies", "chocolate", "candy", "chips", "nuts",
                    "honey", "jam", "peanut_butter", "ketchup", "mustard", "mayonnaise",
                    "soy_sauce", "vinegar", "canned_beans", "canned_tomatoes", "canned_tuna",
                    "frozen_pizza", "ice_cream", "frozen_vegetables", "bacon", "sausage",
                    "ham", "turkey", "salmon", "shrimp", "tofu", "avocado", "mango",
                    "strawberry", "blueberry", "grape", "watermelon", "lemon", "lime",
                    "broccoli", "spinach", "cabbage", "celery", "corn", "peas", "beans",
                    "zucchini", "eggplant", "asparagus", "cauliflower", "sweet_potato",
                    "soup", "sauce", "dressing", "spices", "herbs", "baking_powder",
                    "baking_soda", "vanilla", "cinnamon", "paprika", "cumin", "oregano",
                    "basil", "parsley", "dill", "mint", "ginger", "turmeric", "curry_powder"
                ],
                "categories": {
                    "dairy": [1, 2, 3, 4, 5, 6],
                    "produce": [7, 8, 9, 22, 23, 24, 25, 26, 27, 28, 29, 30],
                    "meat": [10, 11, 12, 13, 60, 61, 62, 63],
                    "bakery": [0, 37, 38, 39, 40],
                    "beverages": [31, 32, 33, 34, 35, 36, 37],
                    "pantry": [14, 15, 16, 17, 18, 19, 20, 21]
                }
            },
            "electronics_retail": {
                "items": [
                    "smartphone", "laptop", "tablet", "smartwatch", "headphones", "earbuds",
                    "keyboard", "mouse", "monitor", "webcam", "usb_cable", "hdmi_cable",
                    "power_bank", "charger", "case", "screen_protector", "memory_card",
                    "flash_drive", "external_hdd", "ssd", "router", "modem", "speaker",
                    "microphone", "gaming_controller", "gaming_headset", "console", "tv",
                    "soundbar", "projector", "camera", "drone", "tripod", "lens",
                    "printer", "scanner", "ink_cartridge", "paper", "desk_lamp",
                    "surge_protector", "extension_cord", "battery", "adapter", "converter",
                    "bluetooth_adapter", "wifi_adapter", "antenna", "cable_organizer",
                    "laptop_stand", "monitor_arm", "ergonomic_chair", "desk_mat",
                    "smart_bulb", "smart_plug", "smart_thermostat", "smart_lock",
                    "security_camera", "doorbell", "alarm_system", "sensor", "remote",
                    "vr_headset", "ar_glasses", "fitness_tracker", "smart_scale",
                    "air_purifier", "humidifier", "fan", "heater", "air_conditioner",
                    "vacuum_robot", "smart_speaker", "streaming_device", "media_player"
                ],
                "categories": {
                    "mobile": [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17],
                    "computing": [6, 7, 8, 9, 18, 19, 20, 34, 35],
                    "audio": [4, 5, 22, 23, 25, 28],
                    "gaming": [24, 25, 26],
                    "smart_home": [50, 51, 52, 53, 54, 55, 56, 57, 58]
                }
            }
        }
        return templates.get(self.domain, templates["grocery_store"])
    
    def generate(self, prompt: str, max_tokens: int = 2000) -> str:
        """Generate mock text."""
        return "Mock response"
    
    def generate_json(self, prompt: str, max_tokens: int = 2000) -> Dict:
        """Generate mock JSON with realistic items."""
        # Order matters: pattern prompts contain "items_sample" too, so they
        # must be detected BEFORE the generic "items" branch.
        lowered = prompt.lower()
        if "patterns_huim" in lowered:
            return self._generate_patterns_json(prompt, huim=True)
        if "patterns_fim" in lowered or "ground-truth purchasing patterns" in lowered:
            return self._generate_patterns_json(prompt, huim=False)
        if "cooccurrence" in lowered or "co-occurrence" in lowered:
            return self._generate_cooccurrence_json(prompt)
        if "item names" in lowered or "items" in lowered:
            return self._generate_items_json(prompt)
        return {"status": "mock_response"}

    def _generate_patterns_json(self, prompt: str, huim: bool) -> Dict:
        """Generate mock FIM/HUIM ground-truth patterns from a pattern prompt."""
        import re

        # Number of patterns to emit (default 5)
        num_match = re.search(r'exactly\s+(\d+)', prompt, re.IGNORECASE)
        num_patterns = int(num_match.group(1)) if num_match else 5

        # Recover the item IDs the prompt offered (lines like "  42: name")
        ids = []
        for line in prompt.splitlines():
            m = re.match(r'\s*(\d+)\s*:\s*\S', line)
            if m:
                ids.append(int(m.group(1)))
        if not ids:
            ids = list(range(1, 81))

        # Spread itemsets across the available IDs without overlap
        patterns = []
        i = 0
        for k in range(num_patterns):
            size = 2 + (k % 3)  # 2, 3, 4, 2, 3, 4 ...
            if i + size > len(ids):
                i = 0
            itemset = sorted(ids[i:i + size])
            i += size
            base = {
                "itemset": itemset,
                "target_support": round(0.05 + 0.03 * (k % 5), 3),
            }
            if huim:
                # Pull min_utility threshold out of the prompt; use 2× as utility
                util_match = re.search(
                    r'(?:δ\s*=\s*|threshold\s*[≥>=]+\s*)(\d+)',
                    prompt,
                )
                min_util = int(util_match.group(1)) if util_match else 1000
                base["target_utility"] = int(min_util * 2 + k * 250)
            patterns.append(base)

        key = "patterns_huim" if huim else "patterns_fim"
        return {key: patterns}
    
    def _generate_items_json(self, prompt: str) -> Dict:
        """Generate mock items JSON."""
        import re
        
        # Extract num_items from prompt
        num_match = re.search(r'(\d+)\s*(?:unique\s+)?(?:item|product)', prompt.lower())
        num_items = int(num_match.group(1)) if num_match else 100
        
        items = self._item_templates["items"]
        
        # Extend if needed
        while len(items) < num_items:
            items = items + [f"item_{i}" for i in range(len(items), num_items)]
        
        items = items[:num_items]
        
        return {
            "items": {str(i + 1): name for i, name in enumerate(items)},
            "categories": self._item_templates.get("categories", {})
        }
    
    def _generate_cooccurrence_json(self, prompt: str) -> Dict:
        """Generate mock co-occurrence pairs."""
        # Common co-occurrence patterns
        pairs = [
            {"items": [1, 4], "strength": 0.8},   # bread-butter
            {"items": [2, 38], "strength": 0.7},  # milk-cereal
            {"items": [3, 4], "strength": 0.6},   # eggs-butter
            {"items": [10, 18], "strength": 0.5}, # chicken-rice
            {"items": [31, 32], "strength": 0.6}, # coffee-tea
            {"items": [36, 44], "strength": 0.7}, # beer-chips
            {"items": [37, 5], "strength": 0.5},  # wine-cheese
            {"items": [14, 15], "strength": 0.6}, # rice-pasta
            {"items": [22, 24], "strength": 0.5}, # tomato-onion
            {"items": [7, 8], "strength": 0.4},   # apple-banana
        ]
        
        return {"cooccurrence": pairs}


def create_llm_client(
    provider: LLMProvider,
    api_keys: Optional[APIKeysConfig] = None,
    use_mock: bool = False,
    domain: str = "grocery_store"
) -> LLMClientBase:
    """
    Create an LLM client for the specified provider.
    
    Args:
        provider: LLM provider to use
        api_keys: API keys configuration
        use_mock: If True, use mock client (no API calls)
        domain: Domain for mock client
    
    Returns:
        LLM client instance
    """
    if use_mock:
        return MockLLMClient(domain=domain)
    
    if api_keys is None:
        # Try to load from default path
        default_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "configs", "api_keys.yaml"
        )
        if os.path.exists(default_path):
            api_keys = APIKeysConfig.from_yaml(default_path)
        else:
            raise ValueError("API keys not provided and default config not found")
    
    config = api_keys.get_config_for_provider(provider)
    
    if provider == LLMProvider.OPENAI:
        if not config["api_key"] or config["api_key"].startswith("your-"):
            raise ValueError("OpenAI API key not configured")
        return OpenAIClient(
            api_key=config["api_key"],
            base_url=config["base_url"],
            model=config["model"]
        )
    
    elif provider == LLMProvider.DEEPSEEK:
        if not config["api_key"] or config["api_key"].startswith("your-"):
            raise ValueError("DeepSeek API key not configured")
        return OpenAIClient(  # DeepSeek uses OpenAI-compatible API
            api_key=config["api_key"],
            base_url=config["base_url"],
            model=config["model"]
        )
    
    elif provider == LLMProvider.GEMINI:
        if not config["api_key"] or config["api_key"].startswith("your-"):
            raise ValueError("Gemini API key not configured")
        return GeminiClient(
            api_key=config["api_key"],
            model=config["model"]
        )
    
    else:
        raise ValueError(f"Unknown provider: {provider}")
