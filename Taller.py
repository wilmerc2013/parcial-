import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.linalg import lu_factor, lu_solve


def resolver(A, b):
    resultados = {}

    t0 = time.time()
    x1 = np.linalg.solve(A, b)
    t1 = time.time() - t0
    resultados["np.linalg.solve"] = (x1, t1, np.linalg.norm(A @ x1 - b))

    t0 = time.time()
    x2 = np.linalg.inv(A) @ b
    t2 = time.time() - t0
    resultados["Inversa"] = (x2, t2, np.linalg.norm(A @ x2 - b))

    t0 = time.time()
    LU, piv = lu_factor(A)
    x3 = lu_solve((LU, piv), b)
    t3 = time.time() - t0
    resultados["LU"] = (x3, t3, np.linalg.norm(A @ x3 - b))

    t0 = time.time()
    x4 = gauss_seidel(A, b)
    t4 = time.time() - t0
    resultados["Gauss-Seidel"] = (x4, t4, np.linalg.norm(A @ x4 - b))

    return resultados

def gauss_seidel(A, b, x0=None, tol=1e-10, max_iter=1000):
    n = len(A)
    if x0 is None:
        x0 = np.zeros_like(b, dtype=float)
    x = x0.copy()
    
    for k in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            suma1 = np.dot(A[i, :i], x[:i])
            suma2 = np.dot(A[i, i+1:], x_old[i+1:])
            x[i] = (b[i] - suma1 - suma2) / A[i, i]
        
        if np.linalg.norm(x - x_old, ord=np.inf) < tol:
            return x
    return x
import numpy as np
import time
import matplotlib.pyplot as plt


def metodo_numpy(A, b):
    inicio = time.time()
    x = np.linalg.solve(A, b)
    tiempo = time.time() - inicio
    error = np.linalg.norm(A @ x - b)
    return x, tiempo, error

def metodo_inversa(A, b):
    inicio = time.time()
    x = np.linalg.inv(A) @ b
    tiempo = time.time() - inicio
    error = np.linalg.norm(A @ x - b)
    return x, tiempo, error

metodos_disp = {
    "solve": metodo_numpy,
    "inv": metodo_inversa
}

def resolver(A, b):
    resultados = {}
    for nombre, metodo in metodos_disp.items():
        resultados[nombre] = metodo(A, b)
    return resultados

A = np.array([
    [10, 2, 3, 0, 0],
    [2, 9, -1, 2, 0],
    [3, -1, 7, 1, 2],
    [0, 2, 1, 8, -2],
    [0, 0, 2, -2, 6]
], dtype=float)

b = np.array([12, 25, 18, 14, 10], dtype=float)

resultados = resolver(A, b)

for metodo, (sol, tiempo, error) in resultados.items():
    print(f"--- {metodo} ---")
    print("Solución:", sol)
    print("Tiempo:", tiempo, "segundos")
    print("Error:", error, "\n")

metodos = list(resultados.keys())
tiempos = [resultados[m][1] for m in metodos]
errores = [resultados[m][2] for m in metodos]

plt.figure(figsize=(8,4))
plt.plot(metodos, tiempos, marker="o", linestyle="-", color="royalblue", label="Tiempo")
plt.title("Comparación de tiempos de ejecución")
plt.ylabel("Tiempo (s)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.show()

plt.figure(figsize=(8,4))
plt.plot(metodos, errores, marker="s", linestyle="--", color="crimson", label="Error")
plt.title("Comparación de precisión (||Ax - b||)")
plt.ylabel("Error")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.show()

def resolver_sistema(A, b):
    resultados = {}
    for nombre, metodo in metodos_disp.items():
        resultados[nombre] = metodo(A, b)
    return resultados

for n in [3, 10, 50]:
    print(f"\n### Sistema {n}x{n} ###")
    A = np.random.rand(n, n) * 10
    A += n * np.eye(n)
    b = np.random.rand(n) * 10
    resultados = resolver_sistema(A, b)
    for metodo, (sol, tiempo, error) in resultados.items():
        print(f"{metodo} -> Tiempo: {tiempo:.6f} s, Error: {error:.6e}")

