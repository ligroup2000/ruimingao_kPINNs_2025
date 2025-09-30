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
from early_stopping import EarlyStopping
random.seed(1234)

alpha, sigma = (0.5, 2)
if alpha == 0.3:
    aa = torch.tensor([3.8524e-01,1.8809e-01,9.2045e-02,5.0064e-02,3.2360e-02,7.8903e-01,1.6161e+00,3.3099e+00,
                       6.7793e+00,1.3885e+01,2.8439e+01,5.8247e+01])
    bb = torch.tensor([3.5908e-01,1.2894e-01,4.6279e-02,1.5892e-02,3.0785e-03,1.0000e+00,2.7849e+00,7.7555e+00, 
                       2.1598e+01,6.0148e+01,1.6750e+02,4.6647e+02])
elif alpha == 0.5:
    aa = torch.tensor([3.4967e-01,2.0735e-01,1.2349e-01,8.6633e-02,8.7347e-02,5.8968e-01,9.9443e-01,1.6770e+00,
                       2.8281e+00,4.7692e+00,8.0427e+00,1.3563e+01])
    bb = torch.tensor([3.5163e-01,1.2364e-01,4.3438e-02,1.4209e-02,1.8169e-03,1.0000e+00,2.8439e+00,8.0878e+00,
                       2.3001e+01,6.5412e+01,1.8603e+02,5.2904e+02])
elif alpha == 0.8:
    aa = torch.tensor([1.8932e-01,1.5259e-01,1.2404e-01,1.3083e-01,3.7063e-01,2.3488e-01,2.9141e-01,3.6155e-01, 
                       4.4857e-01,5.5653e-01,6.9048e-01,8.5667e-01])
    bb = torch.tensor([3.4017e-01,1.1572e-01,3.9294e-02,1.1883e-02,6.5088e-04,1.0000e+00,2.9397e+00,8.6418e+00, 
                       2.5404e+01,7.4681e+01,2.1954e+02,6.4538e+02])
    
component = len(bb)
pi = np.pi
print(component)

if torch.cuda.is_available():
    torch.set_default_tensor_type(torch.cuda.FloatTensor)
print("cuda: 0" if torch.cuda.is_available() else "cpu")

global n
n=3
x_min = torch.tensor([0., -1., -1., -1.])
x_max = torch.tensor([1., 1., 1., 1.])

def function_a(x):
    return (x[:, 1:2]) ** 2/2 + (x[:, 2:3] ** 2)/2 + (x[:, 3:4]) **2/2
    
def function_def_a(x, dim):
    return (x[:, dim:dim+1])
    
def function_c(x): 
    return 4
    
def function_phi(x):
    space = (function_a(x) * 3 * pi ** 2 * torch.sin(pi * x[:, 1:2]) * torch.sin(pi * x[:, 2:3]) * torch.sin(pi * x[:, 3:4])
             + function_c(x) * torch.sin(pi * x[:, 1:2]) * torch.sin(pi * x[:, 2:3]) * torch.sin(pi * x[:, 3:4])
             - function_def_a(x, 1) * pi * torch.cos(pi * x[:, 1:2]) * torch.sin(pi * x[:, 2:3]) * torch.sin(pi * x[:, 3:4])
             - function_def_a(x, 2) * pi * torch.sin(pi * x[:, 1:2]) * torch.cos(pi * x[:, 2:3]) * torch.sin(pi * x[:, 3:4])
             - function_def_a(x, 3) * pi * torch.sin(pi * x[:, 1:2]) * torch.sin(pi * x[:, 2:3]) * torch.cos(pi * x[:, 3:4]))
    #print(space)
    return ((x[:, 0:1].pow(alpha) + x[:, 0:1] ** 2 +  torch.pow(x[:, 0:1], 3 + alpha)) * torch.sin(pi * x[:, 1:2]) * torch.sin(pi * x[:, 2:3]) * torch.sin(pi * x[:, 3:4])
            + (torch.pow(x[:, 0:1], 2*alpha) / math.gamma(2*alpha + 1)
               + math.gamma(alpha + 4) * torch.pow(x[:, 0:1], 3 + 2*alpha) / math.gamma(2*alpha + 4)
               + math.gamma(3) * torch.pow(x[:, 0:1], 2 + alpha) / math.gamma(3 + alpha)) * space)

def initial_condition(x):
    return 0 * torch.sin(pi * x[:, 1:2]) * torch.sin(pi * x[:, 2:3]) * torch.sin(pi * x[:, 3:4])

def exact_solution(x):
    return (x[:, 0:1].pow(alpha) + x[:, 0:1] ** 2 + x[:, 0:1] ** (3+alpha)) * torch.sin(pi * x[:, 1:2]) * torch.sin(pi * x[:, 2:3]) * torch.sin(pi * x[:, 3:4])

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
                      torch.rand(s_p, 1) * (x_max[3] - x_min[3]) + x_min[3],], dim=1)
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
        loss += aa[k-1]/sum(aa)*temp.pow(2).mean()
        sum_u += aa[k-1] / math.gamma(alpha) * (function_a(geom) * (v_xx + v_yy + v_zz) 
                                                - function_c(geom) * v 
                                                + (function_def_a(geom, 1) * v_x + function_def_a(geom, 2) * v_y + function_def_a(geom, 3) * v_z))

    f_loss = loss + (u[:, 0:1] - sum_u).pow(2).mean()
    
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
    u_init = model(init_p)
    ic_loss = (u_init[:, 0:1] - initial_condition(init_p)).pow(2).mean()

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
                t = x_max[0] * torch.ones(50).reshape(-1, 1)
                x = torch.linspace(x_min[1], x_max[1], 50).reshape(-1, 1)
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