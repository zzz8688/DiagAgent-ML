import subprocess
import os

os.chdir(r"E:\DiagAgent-ML")

subprocess.run(["git", "config", "user.name", "zzz8688"])
subprocess.run(["git", "config", "user.email", "2583616628@qq.com"])
subprocess.run(["git", "add", "."])
result = subprocess.run(["git", "commit", "-m", "Initial commit: DiagAgent-ML - 基于大语言模型的故障诊断系统"], capture_output=True, text=True)
print(result.stdout)
print(result.stderr)
subprocess.run(["git", "branch", "-M", "main"])
subprocess.run(["git", "remote", "add", "origin", "git@github.com:zzz8688/DiagAgent-ML.git"])
result = subprocess.run(["git", "push", "-u", "origin", "main"], capture_output=True, text=True)
print(result.stdout)
print(result.stderr)
