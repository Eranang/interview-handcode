from numpy import sqrt

def mySqrt(x: float, tolerance=1e-10, max_iterations=1000) -> float:
    if x < 0:
        raise ValueError("Cannot compute the square root of a negative number.")
    if x == 0:
        return 0

    # # 二分法
    # left, right = 0, x
    # while right - left > tolerance:
    #     mid = (left + right) / 2
    #     if abs(mid * mid - x) < tolerance:
    #         return mid
    #     elif mid * mid < x:
    #         left = mid
    #     else:
    #         right = mid
    # return (left + right) / 2

    # Newton迭代法
    guess = x / 2.0
    for _ in range(max_iterations):
        next_guess = (guess + x / guess) / 2.0
        if abs(next_guess - guess) < tolerance:
            return next_guess
        guess = next_guess
    return guess



if __name__ == "__main__":
    x = 8.0
    tsqrt = sqrt(x)
    psqrt = mySqrt(x=x)
    print(f"预期正确平方根值：{tsqrt:.6f}")
    print(f"代码计算AUC值：{psqrt:.6f}")
    print(f"结果是否一致：{abs(tsqrt - psqrt) < 1e-6}")