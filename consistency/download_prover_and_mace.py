"""
    Downloads and compiles Mace4 and Prover9 from the LADR repository.
    Keeps the compiled binaries in the runtime directory of the script.
"""

import requests 
import tarfile 
import os
import subprocess
import shutil

print("Downloading LADR repo")

r = requests.get("https://www.cs.unm.edu/~mccune/mace4/download/LADR-2009-11A.tar.gz")

with open("LADR-2009-11A.tar.gz", "wb") as f:
    f.write(r.content)
    f.close()

print("Extracting LADR repo")
with tarfile.open("LADR-2009-11A.tar.gz", "r") as f:
    f.extractall('.')
    f.close()

print("Executing the makefile fix")

os.chdir('./LADR-2009-11A/provers.src')

target_lines = [66,69,72,75,78,81,84]

txt = None
with open('Makefile', 'r') as f:
    txt = f.readlines()
    f.close()

if txt is not None:
    for line in target_lines:
        line = line - 1 # off by one error
        txt[line] = txt[line].replace('-lm', '')
        txt[line] = txt[line].rstrip()
        txt[line] = f"{txt[line]} -lm\n"

with open('Makefile', 'w') as f:
    f.writelines(txt)
    f.close()


print("Running the make command")
os.chdir('..')
result = subprocess.run(['make','all'])
if result.returncode == 0:
    print("Mace4 and Prover9 compiled successfully.")
    os.rename('./bin/prover9', '../prover9')
    os.rename('./bin/mace4', '../mace4')
    os.chdir('..')
    os.remove('LADR-2009-11A.tar.gz')
    shutil.rmtree('LADR-2009-11A')
else :
    print("Error compiling Mace4 and Prover9.")