import numpy as np

n = int(input())

keys = np.arange(1, n+1).tolist()

tasks = dict(zip(keys, np.random.randint(1, 20, size= len(keys)).tolist()))

print(tasks)