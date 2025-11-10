import numpy as np
np.set_printoptions(precision=6, suppress=True)


def _run_power_method_for_min_eigenvalue(A):
    print("Найменше власне значення")
    norm_inf = np.max(np.sum(np.abs(A), axis=1))
    print(f"Матриця A:\n{A}")
    print(f"Нескінченна норма ||A||_inf = {norm_inf:.6f}")

    E = np.eye(A.shape[0])
    B = norm_inf * E - A
    print(f"Матриця B = ||A||_inf * E - A:\n{B}")

    x_vec = np.ones(A.shape[0])
    lambda_max_B = 0.0
    num_iterations = 20

    print("\nІтерації для знаходження lambda_max(B):")
    for k in range(num_iterations):
        y_vec = B @ x_vec
        lambda_max_B = y_vec[0] / x_vec[0]

        norm = np.linalg.norm(y_vec)
        if norm == 0:
            print("Вектор став нульовим, зупинка.")
            break
        x_vec = y_vec / norm

        if k < 5 or k == num_iterations - 1:
            print(f"  Ітерація {k + 1}: lambda_max(B) ≈ {lambda_max_B:.6f}")

    print(f"\nЗнайдене максимальне власне значення для B: {lambda_max_B:.6f}")

    lambda_min_A = norm_inf - lambda_max_B
    print(f"\nНайменше власне значення A: lambda_min(A) = ||A||_inf - lambda_max(B)")
    print(f"lambda_min(A) = {norm_inf:.6f} - {lambda_max_B:.6f} = {lambda_min_A:.6f}")
    print("---------------------------------------------------------")
    return lambda_min_A


def _run_jacobi_method(A, num_iterations=4):
    print(f"\nВсі власні значення (Метод Якобі, {num_iterations} ітерації)")
    Ak = A.copy()
    n = Ak.shape[0]
    print(f"Початкова матриця A0:\n{Ak}")

    for k in range(num_iterations):
        max_val = 0.0
        p, q = -1, -1
        for i in range(n):
            for j in range(i + 1, n):
                if abs(Ak[i, j]) > max_val:
                    max_val = abs(Ak[i, j])
                    p, q = i, j

        if max_val == 0.0:
            print("Матриця вже діагональна.")
            break

        a_pp = Ak[p, p]
        a_qq = Ak[q, q]
        a_pq = Ak[p, q]

        if a_pp == a_qq:
            phi = np.pi / 4 * np.sign(a_pq)
        else:
            phi = 0.5 * np.arctan(2 * a_pq / (a_pp - a_qq))

        c = np.cos(phi)
        s = np.sin(phi)

        Uk = np.eye(n)
        Uk[p, p] = c
        Uk[q, q] = c
        Uk[p, q] = -s
        Uk[q, p] = s

        Ak = Uk.T @ Ak @ Uk

        print(f"\nІтерація {k + 1} (p={p}, q={q}, phi={phi:.6f} rad):")
        print(f"Матриця A{k + 1}:\n{Ak}")

    print("\nРезультат методу Якобі (діагональні елементи після 4 ітерацій):")
    eigenvalues = np.diag(Ak)
    print(eigenvalues)
    print("---------------------------------------------------------")
    return eigenvalues


def problem_1_eigenvalue_analysis(A, jacobi_iterations=4):
    print("      ЗАВДАННЯ 1: АНАЛІЗ ВЛАСНИХ ЗНАЧЕНЬ МАТРИЦІ")
    _run_power_method_for_min_eigenvalue(A)
    _run_jacobi_method(A, num_iterations=jacobi_iterations)


def problem_2_modified_newton(num_iterations=5):
    print(f" ЗАВДАННЯ 2: МОДИФІКОВАНИЙ МЕТОД НЬЮТОНА ({num_iterations} ітерацій)")
    def F(x_vec):
        x = x_vec[0]
        y = x_vec[1]
        f1 = np.sin(x - 0.6) - y - 1.6
        f2 = 3 * x - np.cos(y) - 0.9
        return np.array([f1, f2])

    def J(x_vec):
        x = x_vec[0]
        y = x_vec[1]
        df1_dx = np.cos(x - 0.6)
        df1_dy = -1.0
        df2_dx = 3.0
        df2_dy = np.sin(y)
        return np.array([[df1_dx, df1_dy],
                         [df2_dx, df2_dy]])

    x0 = np.array([0.6, 0.0])

    J0 = J(x0)
    try:
        J0_inv = np.linalg.inv(J0)
        print(f"Початкове наближення x0 = {x0}")
        print(f"Матриця Якобі J(x0):\n{J0}")
        print(f"Обернена матриця Якобі J(x0)^-1:\n{J0_inv}")
    except np.linalg.LinAlgError:
        print("Помилка: Матриця Якобі вироджена.")
        return None

    xk = x0.copy()
    print("\nІтерації:")
    for k in range(num_iterations):
        # x_k+1 = x_k - J(x0)^-1 * F(x_k)
        Fk = F(xk)
        delta_x = J0_inv @ Fk
        xk_next = xk - delta_x

        print(f"  Ітерація {k + 1}: x = {xk_next[0]:.6f}, y = {xk_next[1]:.6f}")
        xk = xk_next

    print(f"\nРезультат після {num_iterations} ітерацій:")
    print(f"x ≈ {xk[0]:.6f}, y ≈ {xk[1]:.6f}")

    F_final = F(xk)
    print(f"Перевірка (нев'язка): F(x_final) = {F_final}")
    print("=========================================================")

    return xk


if __name__ == "__main__":
    A = np.array([
        [3.0, 1.0, 0.0, 1.0],
        [1.0, 2.0, 1.0, 0.0],
        [0.0, 1.0, 4.0, 2.0],
        [1.0, 0.0, 2.0, 5.0]
    ])

    problem_1_eigenvalue_analysis(A, jacobi_iterations=4)

    problem_2_modified_newton(num_iterations=5)