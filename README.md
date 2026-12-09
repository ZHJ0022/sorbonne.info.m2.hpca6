# sorbonne.info.m2.hpca6

Project 6: Hull-White Monte Carlo simulation.

Question 1

Estimate zero-coupon bond prices and forward rates on [0,10].

Requires `nvcc` with C++17 support, `make`, and an NVIDIA GPU.

Build and run each question from the project directory:
```bash
make run_q1
make run_q2
make run_q3
```

Each run target builds its executable if needed before running it.

To build a single question without running it, use the corresponding command:

```bash
make question1
make question2
make question3
```

Question 1 writes `results/question1.csv`, read by Questions 2 and 3.
Columns `T,P,f`: maturity, zero coupon bond price, and forward rate.
Question 2 writes `results/question2_theta.csv`.
Question 3 prints both Vega estimates.

Compare the CSV with the analytical model (requires Python 3 and Matplotlib):
```bash
python3 scripts/analyze_question1.py
```

Outputs: `results/question1.png` and `results/question1_summary.txt`.

Remove the executables in `build/` with `make clean`.

