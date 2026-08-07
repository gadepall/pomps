import numpy as np
import matplotlib.pyplot as plt
from numpy import linalg as LA
from common import *

#local imports
from CoordGeo.line.funcs import *
from CoordGeo.triangle.funcs import *
from CoordGeo.conics.funcs import *

# Hyperbola parameters
V = np.array(([-1/2,0],[0,1/2]))
u = np.array(([0,0])).reshape(-1,1)
f = 1
n,c,F,O,lam,P,e = conic_param(V,u,f)

# Endpoints of Latus Recta
StandardEndpointsLeft = chord(V,u,f,omat@n,F[:,0].reshape(-1,1))
StandardEndpointsRight = chord(V,u,f,omat@n,F[:,1].reshape(-1,1))
StandardEndpoints = np.hstack([StandardEndpointsLeft, StandardEndpointsRight])

# Affine conic generation
Of = np.array([1,1])
P = rotmat(np.pi/4)

# Generating the actual endpoints
ActualEndpoints = P@StandardEndpoints+Of[:,np.newaxis]

# X1 and X2 coordinates
# From the labels in solution.py, X1 is ActualEndpoints[:,0] and X2 is ActualEndpoints[:,1]
# But the loop in solution.py skips i=0.  The labels are ['O', 'F1', 'F2', 'X1', 'X2', 'X3', 'X4']
# tri_coords = np.block([O,F,ActualEndpoints]) 
# O is 1 point, F is 2 points. So X1 is at index 3, which is ActualEndpoints[:,0]
# The loop `for i in range(ActualEndpoints.shape[1]): if i == 0: continue` is strange.
# Let's check the labels again.
# vert_labels = ['$\mathbf{O}$','$\mathbf{F}_1$','$\mathbf{F}_2$','$\mathbf{X}_1$','$\mathbf{X}_2$','$\mathbf{X}_3$','$\mathbf{X}_4$']
# tri_coords has shape (2, 7)
# O is (2,1), F is (2,2), ActualEndpoints is (2,4).
# So tri_coords[:,3] is ActualEndpoints[:,0] which is X1
# The loop in solution.py `if i == 0: continue` seems to be skipping X1 and only plotting for X2, X3, X4 if their coordinates are not negative.
# Let's use X1 and X2 as per the labels.
x1_coords = ActualEndpoints[:,0]
x2_coords = ActualEndpoints[:,1]


# Define the functions
g1 = func_param(x1_coords[0], x1_coords[1])
g2 = func_param(x2_coords[0], x2_coords[1])

# Generate data for the first plot
x_range = np.linspace(-5, 5, 400)
y1 = np.vectorize(g1)(x_range)
y2 = np.vectorize(g2)(x_range)

# Create the first plot
plt.figure(figsize=(8, 6))
plt.plot(x_range, y1, label=r'$g(x)$ for $x_1$')
plt.plot(x_range, y2, label=r'$g(x)$ for $x_2$')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Solutions for x1 and x2')
plt.legend()
plt.grid(True)
plt.xlim(-5, 5)
plt.ylim(-5, 5)
plt.savefig('plot1.png')
plt.close()

# Create the second plot (truncated for x1)
plt.figure(figsize=(8, 6))
# Using the range from solution.py for the truncated plot
p = 0.96838
a, b = x1_coords
t1 = (1/b) * np.log((b* (1 - p)) / 2)
t2 = -(1/a) * np.log((a* (1 - p)) / 2)
x_trunc_range = np.linspace(t1, t2, 400)
y1_trunc = np.vectorize(g1)(x_trunc_range)

plt.plot(-x_trunc_range, y1_trunc, label=r'$g(x)$ for $x_1$')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Truncated Plot for x1 (Flipped about y-axis)')
# Setting limits similar to solution.py
# ax = plt.gca()
# ax.spines['top'].set_color('none')
# ax.spines['left'].set_position('zero')
# ax.spines['right'].set_color('none')
# ax.spines['bottom'].set_position('zero')
# ax.set_xlim([-3, 3])
# ax.set_ylim([-3, 3])
plt.xlim(-3, 3)
plt.ylim(-3, 3)
plt.legend()
plt.grid()
# plt.xticks(np.arange(-3, 2, 1.0))
# plt.yticks(np.arange(-1, 2, 1.0))
plt.savefig('plot2.png')
plt.close()

print("Plots saved as plot1.png and plot2.png")
