import matplotlib.pyplot as plt
import numpy as np

# Simulation settings
dt = 1.0
steps = 50

# Kalman Filter matrices
A = np.array([[1, 0, dt, 0],
 [0, 1, 0, dt],
 [0, 0, 1, 0],
 [0, 0, 0, 1]])

H = np.array([[1, 0, 0, 0],
 [0, 1, 0, 0]])

Q = np.eye(4) * 0.01
R = np.eye(2) * 1.0

x = np.array([0, 0, 1, 0.5])
P = np.eye(4)

true_positions = []
measured_positions = []
estimated_positions = []

for _ in range(steps):
 #True Motions 
 x[0] += x[2] * dt
 x[1] += x[3] * dt

 # Noisy measurement
 true_positions.append(x[:2].copy())
 r = np.sqrt(x[0]**2 + x[1]**2)
 theta = np.arctan2(x[1], x[0])
 r_noisy = r + np.random.normal(0, 1.0)
 theta_noisy = theta + np.random.normal(0, 0.02)
 zx = r_noisy * np.cos(theta_noisy)
 zy = r_noisy * np.sin(theta_noisy)
 z = np.array([zx, zy])
 measured_positions.append(z)

 # Kalman prediction
 x_pred = A @ x
 P_pred = A @ P @ A.T + Q
 
 # Kalman update
 y = z - H @ x_pred
 S = H @ P_pred @ H.T + R
 K = P_pred @ H.T @ np.linalg.inv(S)
 x = x_pred + K @ y
 P = (np.eye(4) - K @ H) @ P_pred

 estimated_positions.append(x[:2].copy())

# Plot
true_positions = np.array(true_positions)
measured_positions = np.array(measured_positions)
estimated_positions = np.array(estimated_positions)

plt.figure(figsize=(12, 8))
plt.plot(true_positions[:, 0], true_positions[:, 1], 'g-', label='True Trajectory', linewidth=2)
plt.scatter(measured_positions[:, 0], measured_positions[:, 1], c='r', label='Radar Measurements', alpha=0.6)
plt.plot(estimated_positions[:, 0], estimated_positions[:, 1], 'b--', label='Kalman Estimate', linewidth=2)
plt.scatter(0, 0, color='black', label='Radar (origin)', zorder=5)
plt.annotate("Radar", (0, 0), textcoords="offset points", xytext=(10, 10), ha='left', fontsize=10)

plt.title("Radar Tracking with Kalman Filter", fontsize=16)
plt.xlabel("x (meters)")
plt.ylabel("y (meters)")
plt.axis('equal')
plt.grid(True)
plt.legend()
plt.tight_layout()

#Show and wait for manual close
plt.show()
input("Press Enter to exit...")