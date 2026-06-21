from numpy.random import randint

n = int(input())
n *= 2

min_value = 0
max_value = 100

a = randint(min_value,max_value, size=n).tolist()
print(a)

min = 0
max = 0

if a[0] < a[1]:
    min = a[0];max = a[1]
else:
    min = a[1];max = a[0]

for i in range(2, n, 2):
    if a[i] > a[i + 1]:
        a[i], a[i + 1] = a[i + 1], a[i]
    if a[i] < min:
        min = a[i]
    if a[i + 1] > max: 
        max = a[i + 1]
print(min, ' ', max)