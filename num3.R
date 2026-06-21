n <- readline(as.integer())

a <- array(sample(1: n, size= n, replace= T))

print(a)

max <- a[1]
min <- a[1]

for (i in 2: n) {
  if (max < a[i]) {
    max <- a[i]
  }
  else if (min > a[i]) {
    min <- a[i]
  }
}

print(max)
print(min)