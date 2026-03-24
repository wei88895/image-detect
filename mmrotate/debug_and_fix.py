import sys
import os
import importlib

print("="*60)
print("🔍 DIAGNOSTIC REPORT: WHERE IS PYTHON LOOKING?")
print("="*60)

# 1. Check where 'mmrotate' is currently coming from
try:
    import mmrotate
    print(f"1. [mmrotate] loaded from:\n   -> {mmrotate.__file__}")
except ImportError as e:
    print(f"1. [mmrotate] IMPORT FAILED: {e}")

# 2. Check registry and specific content
try:
    import mmrotate.registry
    print(f"\n2. [mmrotate.registry] loaded from:\n   -> {mmrotate.registry.__file__}")
    
    # Read the file to see if our fix is there
    with open(mmrotate.registry.__file__, 'r', encoding='utf-8') as f:
        content = f.read()
        if "scope = 'mmrotate'" in content or 'scope = "mmrotate"' in content:
            print("   -> STATUS: ✅ 'scope' definition FOUND in this file.")
        else:
            print("   -> STATUS: ❌ 'scope' definition MISSING (This is the stale file!).")

except ImportError:
    print("\n2. [mmrotate.registry] could not be imported.")

# 3. Check visualization (The component failing in your logs)
try:
    import mmrotate.visualization
    print(f"\n3. [mmrotate.visualization] loaded from:\n   -> {mmrotate.visualization.__file__}")
except ImportError:
    print("\n3. [mmrotate.visualization] IMPORT FAILED ❌")
    print("   (This confirms Python is using a version where this folder doesn't exist or isn't registered)")


print("\n" + "="*60)
print("🛠️  THE FIX: RUN THIS COMMAND")
print("="*60)

# Generate the command based on current directory
cwd = os.getcwd()
print("To force Python to use YOUR local code instead of the stale installation,")
print("run this command in your terminal before starting training:\n")

print(f"set PYTHONPATH={cwd};%PYTHONPATH%")

print("\n(Then run your training command immediately after)")

print("\n" + "="*60)
print("🧪 VERIFICATION: SIMULATING THE FIX NOW...")
print("="*60)

# 4. Simulate the fix inside this script to prove it works
try:
    # Force insert current directory to front of path
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    
    # Force reload modules to pick up local changes
    if 'mmrotate' in sys.modules:
        importlib.reload(mmrotate)
    if 'mmrotate.registry' in sys.modules:
        importlib.reload(mmrotate.registry)
        
    # Now try to find the Visualizer
    from mmrotate.registry import VISUALIZERS
    from mmrotate.visualization import RotLocalVisualizer
    
    print(f"✅ SUCCESS! After pointing to local path:")
    print(f"   -> Found RotLocalVisualizer: {RotLocalVisualizer}")
    print(f"   -> Registry Scope: {VISUALIZERS._scope}")
    print("\nCONCLUSION: Your code is correct. The installation was just shadowing it.")

except Exception as e:
    print(f"❌ VERIFICATION FAILED: {e}")