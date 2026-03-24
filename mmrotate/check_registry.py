import os
import sys

print("Checking mmrotate registry...")
try:
    import mmrotate.registry
    file_path = mmrotate.registry.__file__
    print(f"✅ Loaded registry from: {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
        
    print("-" * 20 + " FILE CONTENT " + "-" * 20)
    print(content)
    print("-" * 54)
    
    if "scope = 'mmrotate'" in content or 'scope = "mmrotate"' in content:
        print("RESULT: scope IS defined. The file is correct.")
    else:
        print("RESULT: ❌ scope is MISSING! This file needs to be updated.")
        
except ImportError as e:
    print(f"❌ Failed to import mmrotate.registry: {e}")
except Exception as e:
    print(f"❌ An error occurred: {e}")