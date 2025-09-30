# -*- coding: utf-8 -*-
"""
Created on Mon Mar 31 15:29:08 2025

@author: m1854
"""

#import os
import torch 
from torch import nn 
import numpy as np 
import math 
from collections import OrderedDict
from early_stopping import EarlyStopping 
import random
import pandas as pd
from datetime import datetime

print("cuda: 0" if torch.cuda.is_available() else "cpu")

random.seed(1234)
n = 3
pi = np.pi 
x_min = torch.tensor([-1., -1., -1.])
x_max = torch.tensor([1., 1., 1.])
T, alpha = 1, 1.7

def function_a(x): 
    return torch.exp(-1/2*(x[:, 1:2].pow(2) + x[:, 2:3].pow(2) + x[:, 3:4].pow(2)))

def function_def_a(x, dim):
    return -x[:, dim:dim+1] * torch.exp(-1/2*(x[:, 1:2].pow(2) + x[:, 2:3].pow(2)))

def function_c(x): 
    return ((1-x[:, 1:2].pow(2)) + (1-x[:, 2:3].pow(2)) + (1-x[:, 3:4].pow(2))) * function_a(x) 

def exact_solution(x): 
    return (x[:, 0:1].pow(alpha) + x[:, 0:1].pow(2+alpha) + 1) * (1-x[:, 1:2].pow(2)) * (1-x[:, 2:3].pow(2)) * (1-x[:, 3:4].pow(2))

def function_phi(x):
    time_frac = (math.gamma(alpha + 2)/math.gamma(2) * x[:, 0:1] 
                 + math.gamma(3+alpha)/math.gamma(3) * x[:, 0:1].pow(2))
    tt = x[:, 0:1].pow(alpha + 1) + x[:, 0:1].pow(2+alpha) + 1
    x1 = x[:, 1:2]
    x2 = x[:, 2:3]
    x3 = x[:, 3:4]
    space = ((function_a(x) * 2 * ((1 - x2 ** 2) * (1 - x3 ** 2) + (1 - x1 ** 2) * (1 - x3 ** 2) + (1 - x1 ** 2) * (1 - x2 ** 2)))
            + function_def_a(x, 1) * (2 * x1) * (1 - x2 ** 2) * (1 - x3 ** 2)
            + function_def_a(x, 2) * (2 * x2) * (1 - x1 ** 2) * (1 - x3 ** 2)
            + function_def_a(x, 3) * (2 * x3) * (1 - x1 ** 2) * (1 - x2 ** 2)
            + function_c(x) * (1 - x1 ** 2) * (1 - x2 ** 2) * (1 - x3 ** 2))
    
    return (time_frac  * (1-x[:, 1:2].pow(2)) * (1-x[:, 2:3].pow(2)) + tt * space)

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

        self.layers = nn.Sequential(layerDict)
    def forward(self, x):
        u = self.layers(x)
        return u
    
def loss(model, a, x1, x2, x3, Tmesh, b_p, x_min, x_max, step): 
    temp = torch.zeros_like(x1)
    geom_0 = torch.cat([Tmesh[0] * torch.ones_like(x1), x1, x2, x3], dim=1)
    geom_0.requires_grad=True
    u = model(geom_0)
    temp += -a[N-1] * torch.autograd.grad(u, geom_0, create_graph=True, grad_outputs=torch.ones_like(u))[0][:, 0:1]
    
    for n in range(1, N-1): 
        geom_1 = torch.cat([Tmesh[n] * torch.ones_like(x1), x1, x2, x3], dim=1)
        geom_2 = torch.cat([Tmesh[n-1] * torch.ones_like(x1), x1, x2, x3], dim=1)
        geom_1.requires_grad = True
        geom_2.requires_grad = True 
        temp += -(a[N-n-2] - a[N-n-1])/tau * (model(geom_1) - model(geom_2)) 
        
    geom_1 = torch.cat([Tmesh[N-1] * torch.ones_like(x1), x1, x2, x3], dim=1)
    geom_2 = torch.cat([Tmesh[N-2] * torch.ones_like(x1), x1, x2, x3], dim=1)
    geom_1.requires_grad = True
    geom_2.requires_grad = True 
    temp += a[0]/tau * (model(geom_1) - model(geom_2))
    
    temp = temp /(tau * math.gamma(2-alpha))
    
    geom = geom_1
    u = model(geom) 
    u_x = torch.autograd.grad(u, geom, create_graph=True, grad_outputs=torch.ones_like(u))[0][:, 1:2]
    u_y = torch.autograd.grad(u, geom, create_graph=True, grad_outputs=torch.ones_like(u))[0][:, 2:3]
    u_z = torch.autograd.grad(u, geom, create_graph=True, grad_outputs=torch.ones_like(u))[0][:, 3:4]
    u_xx = torch.autograd.grad(u_x, geom, create_graph=True, grad_outputs=torch.ones_like(u_x))[0][:, 1:2]
    u_yy = torch.autograd.grad(u_y, geom, create_graph=True, grad_outputs=torch.ones_like(u_y))[0][:, 2:3]
    u_zz = torch.autograd.grad(u_z, geom, create_graph=True, grad_outputs=torch.ones_like(u_y))[0][:, 3:4]

    f_loss = (temp 
              + function_c(geom) * u 
              - (function_def_a(geom, 1) * u_x + function_def_a(geom, 2) * u_y + function_def_a(geom, 3) * u_z) 
              - function_a(geom) * (u_xx + u_yy + u_zz) 
              - function_phi(geom))
    f_loss = f_loss.pow(2).mean()

    p_bound = torch.cat([torch.rand(b_p, 1) * T, 
                         torch.rand(b_p, 1) * (x_max[0] - x_min[0]) + x_min[0], 
                         torch.rand(b_p, 1) * (x_max[1] - x_min[1]) + x_min[1],
                         torch.rand(b_p, 1) * (x_max[2] - x_min[2]) + x_min[2]], dim=1)
    bc_loss = torch.zeros(b_p).pow(2).mean()
    for dim in range(3):
        p_l = p_bound.clone()
        p_l[:, dim+1:dim+2] = x_min[dim] * torch.ones(b_p, 1) 
        p_r = p_bound.clone()
        p_r[:, dim+1:dim+2] = x_max[dim] * torch.ones(b_p, 1)

        bc_loss += (model(p_l) - exact_solution(p_l)).pow(2).mean() + (model(p_r) - exact_solution(p_r)).pow(2).mean()

    ic_p = torch.cat([Tmesh[0] * torch.ones_like(x1), x1, x2, x3], dim=1) 
    ic_p.requires_grad = True
    u_init = model(ic_p)
    ic_loss = (u_init[:, 0:1] - exact_solution(ic_p)).pow(2).mean()
    u_def_init = torch.autograd.grad(u_init[:, 0:1], ic_p, create_graph=True, grad_outputs=torch.ones_like(u_init[:, 0:1]))[0][:, 0:1]
    ic_loss += u_def_init.pow(2).mean()

    loss = f_loss + bc_loss + ic_loss

    return loss

layers = [4] + [32] * 3 + [1]
model = PINN(layers)
lr = [1e-2, 1e-3, 1e-4] 
b_p = 500
N0 = [200, 400, 600, 800]
N_k = 0
while N_k <= len(N0)-1:
    N = N0[N_k]
    N_k += 1
    Tmesh = torch.linspace(0, T, N).reshape(-1, 1)
    model = PINN(layers)
    tau = (Tmesh[1:, :] - Tmesh[0:len(Tmesh)-1, :]).mean()
    Num = torch.arange(N)
    a = ((Num + 1).pow(2-alpha) - Num.pow(2-alpha)) * tau.pow(2-alpha)/(2-alpha)
    X = torch.rand(10*N)
    
    losses = []
    pred_loss = []
    number = 0
    min_loss = 0.5 
    early_stopping = EarlyStopping()
    df = pd.DataFrame(columns=['time', 'step','train loss', 'pred loss','L_2 relative error'])
    new_file = "fpinn"
    file_name = f"{new_file}_3D{alpha}_{N}.csv"
    df.to_csv(file_name, index=False)
    pth_dict = f"{new_file}_3D{alpha}_{N}.pth"
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    number += 1
    for i in range(50000):
    
        number = torch.multinomial(X, num_samples=N, replacement=False) 
        value, indice = torch.sort(X[number]* (x_max[0] - x_min[0]) + x_min[0])
        x1 = value.reshape(-1, 1)
        number = torch.multinomial(X, num_samples=N, replacement=False)
        value, indice = torch.sort(X[number]* (x_max[1] - x_min[1]) + x_min[1])
        x2 = value.reshape(-1, 1)
        number = torch.multinomial(X, num_samples=N, replacement=False)
        value, indice = torch.sort(X[number]* (x_max[2] - x_min[2]) + x_min[2])
        x3 = value.reshape(-1, 1)
        model.train()
        optimizer.zero_grad()
        error = loss(model, a, x1, x2, x3, Tmesh, b_p, x_min, x_max, i)
        error.backward()
        optimizer.step()
        with torch.no_grad():
            model.eval()
            x = torch.linspace(x_min[0], x_max[0], 100).reshape(-1, 1) 
            pred_y = model(torch.cat([T * torch.ones_like(x), x, x, x], dim=1))
            exact_y = exact_solution(torch.cat([T * torch.ones_like(x), x, x, x], dim=1))
            err_test = torch.linalg.norm(pred_y - exact_y) / torch.linalg.norm(exact_y)
            err_f = (pred_y - exact_y).pow(2).mean()
    
            
        if err_test < min_loss:
            min_loss = err_test
            print('Step: %d, Loss: %.5e, L_2 relative error: %.5e' % (i, error.item(), err_test.detach().cpu().numpy().item()), flush=True)
            torch.save(model.state_dict(), pth_dict)
                
        if i % 1000 == 0 or i == 50000 - 1:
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