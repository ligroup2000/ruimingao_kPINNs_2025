# -*- coding: utf-8 -*-
"""
Created on Tue May  6 20:03:53 2025

@author: MarriyaGao
"""

import torch 
from torch import nn 
import numpy as np 
import math 
from collections import OrderedDict
from early_stopping import EarlyStopping 
import random
import pandas as pd
from datetime import datetime


random.seed(1234)

print("cuda: 0" if torch.cuda.is_available() else "cpu")

alpha, sigma = (1.7, 2)
new_file = "FP2_3D"
file_name = f"{new_file}_{alpha}.csv"
pth_dict = f"{new_file}_{alpha}.pth"

if alpha == 1.2:
    aa=torch.tensor([3.8699e-01,1.7195e-01,7.6495e-02,3.6423e-02,1.9209e-02,8.7098e-01,1.9603e+00, 
                     4.4119e+00,9.9297e+00,2.2348e+01,5.0298e+01,1.1320e+02,2.5478e+02])
    bb=torch.tensor([3.6276e-01,1.3159e-01,4.7724e-02,1.6846e-02,4.1928e-03,1.0000e+00,2.7567e+00, 
                     7.5993e+00,2.0949e+01,5.7749e+01,1.5919e+02,4.3885e+02,1.2098e+03])
elif alpha == 1.5:
    aa = torch.tensor([3.4967e-01,2.0735e-01,1.2349e-01,8.6633e-02,8.7347e-02,5.8968e-01,9.9443e-01, 
                       1.6770e+00,2.8281e+00,4.7692e+00,8.0427e+00,1.3563e+01])
    bb = torch.tensor([3.5163e-01,1.2364e-01,4.3438e-02,1.4209e-02,1.8169e-03,1.0000e+00,2.8439e+00, 
                       8.0878e+00,2.3001e+01,6.5412e+01,1.8603e+02,5.2904e+02])
elif alpha == 1.7:
    aa = torch.tensor([2.5897e-01,1.8804e-01,1.3746e-01,1.2563e-01,2.2754e-01,3.5668e-01,4.9125e-01,
                       6.7658e-01,9.3185e-01,1.2834e+00,1.7676e+00,2.4345e+00])
    bb = torch.tensor([3.4403e-01,1.1836e-01,4.0660e-02,1.2655e-02,1.0142e-03,1.0000e+00,2.9067e+00, 
                       8.4491e+00,2.4559e+01,7.1388e+01,2.0751e+02,6.0317e+02])

component = len(bb)
pi = np.pi
print(component)

n=3
x_min = torch.tensor([0., -1., -1., -1.])
x_max = torch.tensor([1., 1., 1., 1.])

def function_a(x):
    return torch.exp(-1/2*(x[:, 1:2].pow(2) + x[:, 2:3].pow(2) + x[:, 3:4].pow(2)))

def function_def_a(x, dim): 
    return -x[:, dim:dim+1] * torch.exp(-1/2*(x[:, 1:2].pow(2) + x[:, 2:3].pow(2) + x[:, 3:4].pow(2))) 

def function_c(x): 
    return ((1-x[:, 1:2].pow(2)) + (1-x[:, 2:3].pow(2)) + (1 - x[:, 3:4].pow(2))) * function_a(x) 

def exact_solution(x): 
    return (x[:, 0:1].pow(alpha+1) + x[:, 0:1].pow(2+alpha) + 1) * (1-x[:, 1:2].pow(2)) * (1-x[:, 2:3].pow(2)) * (1-x[:, 3:4].pow(2))

def initial_condition(x):
    return  (1-x[:, 1:2].pow(2)) * (1-x[:, 2:3].pow(2)) * (1-x[:, 3:4].pow(2))

def def_initial(x): 
    return 0 

def function_phi(x): 
    x1 = x[:, 1:2]
    x2 = x[:, 2:3]
    x3 = x[:, 3:4]
    space = ((function_a(x) * 2 * ((1 - x2 ** 2) * (1 - x3 ** 2) + (1 - x1 ** 2) * (1 - x3 ** 2) + (1 - x1 ** 2) * (1 - x2 ** 2)))
            + function_def_a(x, 1) * (2 * x1) * (1 - x2 ** 2) * (1 - x3 ** 2)
            + function_def_a(x, 2) * (2 * x2) * (1 - x1 ** 2) * (1 - x3 ** 2) 
            + function_def_a(x, 3) * (2 * x3) * (1 - x1 ** 2) * (1 - x2 ** 2)
            + function_c(x) * (1 - x1 ** 2) * (1 - x2 ** 2) * (1 - x3 ** 2))
    
    return (((1+alpha)*x[:, 0:1].pow(alpha) + (2+alpha)*x[:, 0:1].pow(1 + alpha)) * (1 - x1 ** 2) * (1 - x2 ** 2) * (1 - x3 ** 2)
            + (x[:, 0:1].pow(2*alpha) * math.gamma(alpha+2) / math.gamma(2*alpha+1)
              + x[:, 0:1].pow(alpha-1) * math.gamma(1) / math.gamma(alpha)
              + x[:, 0:1].pow(2*alpha+1) * math.gamma(3+alpha) / math.gamma(2*alpha+2)) * space)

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
    
    geom = torch.cat([torch.rand(s_p, 1) * (x_max[0] - x_min[0]) + x_min[0],
                      torch.rand(s_p, 1) * (x_max[1] - x_min[1]) + x_min[1],
                      torch.rand(s_p, 1) * (x_max[2] - x_min[2]) + x_min[2], 
                      torch.rand(s_p, 1) * (x_max[3] - x_min[3]) + x_min[3]], dim=1)
    geom.requires_grad = True

    u = model(geom)
    loss = torch.zeros(s_p).pow(2).mean()
    sum_u = function_phi(geom)
     
    for k in range(1, component + 1):
        v = u[:, k:k+1]
        grads = torch.autograd.grad(v, geom, create_graph=True, grad_outputs=torch.ones_like(v))
        v_t = grads[0][:, 0:1]
        v_x = grads[0][:, 1:2]
        v_y = grads[0][:, 2:3]
        v_z = grads[0][:, 3:4]
        v_xx = torch.autograd.grad(v_x, geom, create_graph=True, grad_outputs=torch.ones_like(v_x))[0][:, 1:2]
        v_yy = torch.autograd.grad(v_y, geom, create_graph=True, grad_outputs=torch.ones_like(v_y))[0][:, 2:3]
        v_zz = torch.autograd.grad(v_z, geom, create_graph=True, grad_outputs=torch.ones_like(v_z))[0][:, 3:4]

        temp = v_t + bb[k-1] * v - u[:, 0:1]
        loss += aa[k-1]/sum(aa) * temp.pow(2).mean()
        sum_u += aa[k-1] / math.gamma(alpha-1) * (function_a(geom) * (v_xx + v_yy + v_zz) 
                                                  - function_c(geom) * v 
                                                  + (function_def_a(geom, 1) * v_x + function_def_a(geom, 2) * v_y + function_def_a(geom, 3) *v_z))

    u_t = torch.autograd.grad(u[:, 0:1], geom, create_graph=True, grad_outputs=torch.ones_like(u[:, 0:1]))[0][:, 0:1]
    f_loss = loss + (u_t - sum_u).pow(2).mean()
    
    bc_loss = torch.zeros(b_p).pow(2).mean()
    p_bound = torch.cat([torch.rand(b_p, 1) * (x_max[0] - x_min[0]) + x_min[0],
                         torch.rand(b_p, 1) * (x_max[1] - x_min[1]) + x_min[1],
                         torch.rand(b_p, 1) * (x_max[2] - x_min[2]) + x_min[2],
                         torch.rand(b_p, 1) * (x_max[3] - x_min[3]) + x_min[3]], dim=1)
    for dim in range(n):
        p_l = p_bound.clone()
        p_l[:, dim+1:dim+2] = x_min[dim+1] * torch.ones(b_p, 1)
        p_r = p_bound.clone()
        p_r[:, dim+1:dim+2] = x_max[dim+1] * torch.ones(b_p, 1)   
        
        for k in range(0, component + 1):      
            u_l = model(p_l)[:, k:k+1]
            u_r = model(p_r)[:, k:k+1]
            bc_loss += ((u_l - 0).pow(2).mean() + (u_r - 0).pow(2).mean())

    init_p = torch.cat([torch.zeros(i_p, 1), 
                        torch.rand(i_p, 1) * (x_max[1] - x_min[1]) + x_min[1],
                        torch.rand(i_p, 1) * (x_max[2] - x_min[2]) + x_min[2], 
                        torch.rand(i_p, 1) * (x_max[3] - x_min[3]) + x_min[3]], dim=1)
    init_p.requires_grad = True
    u_init = model(init_p)
    ic_loss = (u_init[:, 0:1] - initial_condition(init_p)).pow(2).mean()
    u_def_init = torch.autograd.grad(u_init[:, 0:1], init_p, create_graph=True, grad_outputs=torch.ones_like(u_init[:, 0:1]))[0][:, 0:1]
    ic_loss += (u_def_init - def_initial(init_p)).pow(2).mean()

    for k in range(1, component + 1):
        ic_loss +=  u_init[:, k:k+1].pow(2).mean()

    loss = f_loss + bc_loss + ic_loss
    
    #if step%1000 == 0:   
    #    print('function loss is:', f_loss, 'boundary loss is:', bc_loss, 'initial loss is:', ic_loss)

    return loss

layers = [4] + [32] * 4 + [component + 1]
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
    early_stopping = EarlyStopping()
    df = pd.DataFrame(columns=['time', 'step','train loss', 'pred loss','L_2 relative error'])
    new_file = "SOE"
    file_name = f"{new_file}_3D{alpha}_{N}.csv"
    df.to_csv(file_name, index=False)
    pth_dict = f"{new_file}_3D{alpha}_{N}.pth"
    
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
                pred_y = model(torch.cat([t, x, x, x], dim=1))
                exact_y = exact_solution(torch.cat([t, x, x, x], dim=1))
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
    
            early_stopping(err_test, model)
            if early_stopping.early_stop:
                print("Early stopping")
                break