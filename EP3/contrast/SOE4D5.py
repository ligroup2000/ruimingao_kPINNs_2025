# -*- coding: utf-8 -*-
"""
Created on Thu Apr 10 15:36:27 2025

@author: MarriyaGao
"""

import torch 
from torch import nn 
import numpy as np 
import math 
from collections import OrderedDict 
import random
import pandas as pd 
from datetime import datetime
random.seed(1234)

alpha, sigma = (0.5, 2)
new_file = "VIE1_4D"
file_name = f"{new_file}_{alpha}.csv"
pth_dict = f"{new_file}_{alpha}.pth"

if alpha == 0.3:
    aa = torch.tensor([2.5897e-01,1.8804e-01,1.3746e-01,1.2563e-01,2.2754e-01,3.5668e-01,
                       4.9125e-01,6.7658e-01,9.3185e-01,1.2834e+00]).double()
    bb = torch.tensor([3.4403e-01,1.1836e-01,4.0660e-02,1.2655e-02,1.0142e-03,1.0000e+00,
                       2.9067e+00,8.4491e+00,2.4559e+01,7.1388e+01]).double()
elif alpha == 0.5:
    aa = torch.tensor([3.4967e-01,2.0735e-01,1.2349e-01,8.6633e-02,8.7347e-02,5.8968e-01,
                       9.9443e-01,1.6770e+00,2.8281e+00,4.7692e+00]).double()
    bb = torch.tensor([3.5163e-01,1.2364e-01,4.3438e-02,1.4209e-02,1.8169e-03,1.0000e+00,
                       2.8439e+00,8.0878e+00,2.3001e+01,6.5412e+01]).double()
elif alpha == 0.7:
    aa = torch.tensor([3.8524e-01,1.8809e-01,9.2045e-02,5.0064e-02,3.2360e-02,7.8903e-01,
                       1.6161e+00,3.3099e+00,6.7793e+00,1.3885e+01]).double()
    bb = torch.tensor([3.5908e-01,1.2894e-01,4.6279e-02,1.5892e-02,3.0785e-03,1.0000e+00,
                       2.7849e+00,7.7555e+00,2.1598e+01,6.0148e+01]).double()
    
component = len(bb)
pi = np.pi
print(component)

if torch.cuda.is_available():
    torch.set_default_tensor_type(torch.cuda.FloatTensor)
print("cuda: 0" if torch.cuda.is_available() else "cpu")

n=4
x_min = torch.tensor([0., -1., -1., -1., -1.])
x_max = torch.tensor([1., 1., 1., 1., 1., 1.])

def function_phi(x):
    return ((x[:, 0:1].pow(2-2*alpha)*math.gamma(1-alpha)*math.gamma(2-alpha)/math.gamma(3-2*alpha)
            + x[:, 0:1].pow(4-alpha)*math.gamma(1-alpha)*math.gamma(4)/math.gamma(5-alpha)
            - x[:, 0:1].pow(1-alpha) - x[:, 0:1].pow(3)) 
            * 4 * (torch.cosh(x[:, 1:2]) * torch.cosh(x[:, 2:3]) * torch.cosh(x[:, 3:4]) * torch.cosh(x[:, 4:5])))

def exact_solution(x):
    return (x[:, 0:1].pow(1-alpha)+x[:, 0:1].pow(3))*(torch.cosh(x[:, 1:2]) * torch.cosh(x[:, 2:3]) * torch.cosh(x[:, 3:4])* torch.cosh(x[:, 4:5]))

class PINN(nn.Module):
    def __init__(self, layers):
        super(PINN, self).__init__()
        self.depth = len(layers) - 1
        self.activation = nn.Tanh
        layer_list = list()

        for i in range(self.depth - 1):
            layer_list.append(
                ('layer_%d' % i, nn.Linear(layers[i], layers[i+1]))
            )
            layer_list.append(('activation_%d' % i, self.activation()))

        layer_list.append(
            ('layer_%d' % (self.depth - 1), nn.Linear(layers[-2], layers[-1]))
        )
        layerDict = OrderedDict(layer_list)

        self.layers = nn.Sequential(layerDict
                                   )
    def forward(self, x):
        u = self.layers(x)
        return u
    
def loss(model, s_p, b_p, i_p, x_min, x_max, step):

    lam = 1
    geom = torch.cat([torch.rand(s_p, 1) * (x_max[0] - x_min[0]) + x_min[0],
                      torch.rand(s_p, 1) * (x_max[1] - x_min[1]) + x_min[1],
                      torch.rand(s_p, 1) * (x_max[2] - x_min[2]) + x_min[2],
                      torch.rand(s_p, 1) * (x_max[3] - x_min[3]) + x_min[3],
                      torch.rand(s_p, 1) * (x_max[4] - x_min[4]) + x_min[4]], dim=1)
    geom.requires_grad = True

    u = model(geom)
    loss = torch.zeros(s_p).pow(2).mean()
    u0 = u[:, 0:1]
    u0_X = torch.autograd.grad(u0, geom, create_graph=True, grad_outputs=torch.ones_like(u0))
    u0_x1, u0_x2, u0_x3, u0_x4 = u0_X[0][:, 1:2], u0_X[0][:, 2:3], u0_X[0][:, 3:4], u0_X[0][:, 4:5]
    u0_x1x1 = torch.autograd.grad(u0_x1, geom, create_graph=True, grad_outputs=torch.ones_like(u0_x1))[0][:, 1:2]
    u0_x2x2 = torch.autograd.grad(u0_x2, geom, create_graph=True, grad_outputs=torch.ones_like(u0_x2))[0][:, 2:3]
    u0_x3x3 = torch.autograd.grad(u0_x3, geom, create_graph=True, grad_outputs=torch.ones_like(u0_x3))[0][:, 3:4]
    u0_x4x4 = torch.autograd.grad(u0_x4, geom, create_graph=True, grad_outputs=torch.ones_like(u0_x4))[0][:, 4:5]
    sum_u = -u0_x1x1 - u0_x2x2 - u0_x3x3 - u0_x4x4
     
    for k in range(1, component + 1):
        v = u[:, k:k+1]
        grads = torch.autograd.grad(v, geom, create_graph=True, grad_outputs=torch.ones_like(v))
        v_t = grads[0][:, 0:1]
        v_x1, v_x2, v_x3, v_x4 = grads[0][:, 1:2], grads[0][:, 2:3], grads[0][:, 3:4], grads[0][:, 4:5]
        v_x1x1 = torch.autograd.grad(v_x1, geom, create_graph=True, grad_outputs=torch.ones_like(v_x1))[0][:, 1:2]
        v_x2x2 = torch.autograd.grad(v_x2, geom, create_graph=True, grad_outputs=torch.ones_like(v_x2))[0][:, 2:3]
        v_x3x3 = torch.autograd.grad(v_x3, geom, create_graph=True, grad_outputs=torch.ones_like(v_x3))[0][:, 3:4]
        v_x4x4 = torch.autograd.grad(v_x4, geom, create_graph=True, grad_outputs=torch.ones_like(v_x4))[0][:, 4:5]
        
        temp = v_t + bb[k-1] * v - u[:, 0:1]
        loss += aa[k-1]/sum(aa) * temp.pow(2).mean()
        sum_u += aa[k-1] * (v_x1x1 + v_x2x2 + v_x3x3 + v_x4x4)
        
    f_loss = loss + (sum_u - function_phi(geom)).pow(2).mean()
    
    bc_loss = torch.zeros(b_p).pow(2).mean()
    p_bound = torch.cat([torch.rand(b_p, 1) * (x_max[0] - x_min[0]) + x_min[0],
                         torch.rand(b_p, 1) * (x_max[1] - x_min[1]) + x_min[1],
                         torch.rand(b_p, 1) * (x_max[2] - x_min[2]) + x_min[2], 
                         torch.rand(b_p, 1) * (x_max[3] - x_min[3]) + x_min[3],
                         torch.rand(b_p, 1) * (x_max[4] - x_min[4]) + x_min[4]], dim=1)
    for dim in range(n):
        p_l = p_bound.clone()
        p_l[:, dim+1:dim+2] = x_min[dim+1] * torch.ones(b_p, 1)
        p_r = p_bound.clone()
        p_r[:, dim+1:dim+2] = x_max[dim+1] * torch.ones(b_p, 1)   
        u_l = model(p_l)[:, 0:1]
        u_r = model(p_r)[:, 0:1]
        bc_loss += ((u_l - exact_solution(p_l)).pow(2).mean() + (u_r - exact_solution(p_r)).pow(2).mean())

    init_p = torch.cat([torch.zeros(i_p, 1), 
                        torch.rand(i_p, 1) * (x_max[1] - x_min[1]) + x_min[1], 
                        torch.rand(i_p, 1) * (x_max[2] - x_min[2]) + x_min[2], 
                        torch.rand(i_p, 1) * (x_max[3] - x_min[3]) + x_min[3],
                        torch.rand(i_p, 1) * (x_max[4] - x_min[4]) + x_min[4]], dim=1)
    u_init = model(init_p)
    ic_loss = (u_init[:, 0:1] - 0).pow(2).mean()

    for k in range(1, component + 1):
        ic_loss +=  u_init[:, k:k+1].pow(2).mean()

    loss = f_loss + bc_loss + ic_loss 
    #+ lam/2 * torch.sum(model.layers.layer_2.weight).pow(2).sqrt()
    
    
    #if step%100 == 0:   
    #   print('function loss is:', f_loss, 'boundary loss is:', bc_loss, 'initial loss is:', ic_loss)

    return loss


layers = [5] + [32] * 4 + [component + 1]
model = PINN(layers)
lr = [1e-2, 1e-3, 1e-4] 
n_steps = [50000, 50000, 50000]
b_p = 500
N0 = [200, 400, 600, 800]
N_k = 0

while N_k <= len(N0)-1:
    N = N0[N_k]
    N_k += 1
    model = PINN(layers)
    losses = []
    pred_loss = []
    number = 0
    min_loss = 0.1 
    df = pd.DataFrame(columns=['time', 'step','train loss', 'pred loss','L_2 relative error'])
    new_file = "SOE"
    file_name = f"{new_file}_VIE{alpha}_{N}.csv"
    df.to_csv(file_name, index=False)
    pth_dict = f"{new_file}_VIE{alpha}_{N}.pth"
    
    while number < 1:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        nsteps = n_steps[number]
        number += 1
        for i in range(nsteps):
    
            model.train()
            optimizer.zero_grad()
            error = loss(model, N, b_p, N, x_min, x_max, i)
            error.backward()
            optimizer.step()
            with torch.no_grad():
                model.eval()
                t = x_max[0] * torch.ones(100).reshape(-1, 1)
                x = torch.linspace(x_min[1], x_max[1], 100).reshape(-1, 1)
                pred_y = model(torch.cat([t, x, x, x, x], dim=1))
                exact_y = exact_solution(torch.cat([t, x, x, x, x], dim=1))
                err_test = torch.linalg.norm(torch.abs(pred_y[:, 0:1] - exact_y))/torch.linalg.norm(exact_y)
                err_f = (pred_y[:, 0:1] - exact_y).pow(2).mean()
                
            if err_test < min_loss:
                min_loss = err_test
                print('Step: %d, Loss: %.5e, L_2 relative error: %.5e' % (i, error.item(), err_test.detach().cpu().numpy().item()), flush=True)
                torch.save(model.state_dict(), pth_dict)
                
            if i % 1000 == 0 or i == nsteps - 1:
                print(i, error.item(), err_test.detach().cpu().numpy(), flush=True)
                losses.append(error.item())
                time = "%s"%datetime.now()
                step = "Step[%d]"%i
                train_loss = "%f"%error
                pred_loss = "%f"%err_f
                L_2_relative_error = "%f"%err_test          
                list1 = [time, step, train_loss, pred_loss, L_2_relative_error]
                data = pd.DataFrame([list1])
                data.to_csv(file_name, mode='a', header=False, index=False)
