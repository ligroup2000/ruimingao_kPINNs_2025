import torch 
from torch import nn 
import numpy as np 
import math 
from collections import OrderedDict 
import random
import pandas as pd 
from datetime import datetime
random.seed(1234)

alpha = 0.3
T = 1
new_file = "VIE1_4D"
file_name = f"{new_file}_{alpha}.csv"
pth_dict = f"{new_file}_{alpha}.pth" 
pi = np.pi

if torch.cuda.is_available():
    torch.set_default_tensor_type(torch.cuda.FloatTensor)
print("cuda: 0" if torch.cuda.is_available() else "cpu")

n=3
x_min = torch.tensor([-1., -1., -1., -1.])
x_max = torch.tensor([ 1., 1., 1., 1.]) 

def function_phi(x):
    return ((x[:, 0:1].pow(2-2*alpha)*math.gamma(1-alpha)*math.gamma(2-alpha)/math.gamma(3-2*alpha)
            + x[:, 0:1].pow(4-alpha)*math.gamma(1-alpha)*math.gamma(4)/math.gamma(5-alpha)
            - x[:, 0:1].pow(1-alpha) - x[:, 0:1].pow(3)) 
            * 4 * (torch.cosh(x[:, 1:2]) * torch.cosh(x[:, 2:3]) * torch.cosh(x[:, 3:4]) * torch.cosh(x[:, 4:5])))

def exact_solution(x):
    return (x[:, 0:1].pow(1-alpha)+x[:, 0:1].pow(3))*(torch.cosh(x[:, 1:2]) * torch.cosh(x[:, 2:3]) * torch.cosh(x[:, 3:4]) * torch.cosh(x[:, 4:5]))


def gauss_intergral(f, a, b, n=10): 
    x, w = np.polynomial.legendre.leggauss(n) 
    t = 0.5 * (b - a) * x + 0.5 * (a + b) 
    integral = 0.5 * (b - a) * np.sum(w * f(t))
    return integral

class PINN(nn.Module):
    torch.set_default_dtype(torch.float64)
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
    
def loss(model, x1, x2, x3, x4, Tmesh, b_p, x_min, x_max, step):

    G_p = 4
    Gauss_x, Gauss_w = np.polynomial.legendre.leggauss(4)
    temp_sum = torch.zeros_like(x1)
    for n in range(1, N): 
        tau = Tmesh[n] - Tmesh[n-1]
        temp = torch.zeros_like(x1)
        for k in range(G_p): 
            inter_t = tau/2 * Gauss_x[k] + (Tmesh[n-1] + Tmesh[n])/2
            geom_x = torch.cat([inter_t * torch.ones_like(x1), 
                                x1, x2, x3, x4], dim=1)
            geom_x.requires_grad = True 
            u_f = model(geom_x)
            uf = torch.autograd.grad(u_f, geom_x, create_graph=True, grad_outputs=torch.ones_like(u_f))
            uf_x = uf[0][:, 1:2]; uf_y = uf[0][:, 2:3]; uf_z = uf[0][:, 3:4]; uf_w = uf[0][:, 4:5]
            uf_xx = torch.autograd.grad(uf_x, geom_x, create_graph=True, grad_outputs=torch.ones_like(uf_x))[0][:, 1:2]
            uf_yy = torch.autograd.grad(uf_y, geom_x, create_graph=True, grad_outputs=torch.ones_like(uf_y))[0][:, 2:3]
            uf_zz = torch.autograd.grad(uf_z, geom_x, create_graph=True, grad_outputs=torch.ones_like(uf_z))[0][:, 3:4]
            uf_ww = torch.autograd.grad(uf_w, geom_x, create_graph=True, grad_outputs=torch.ones_like(uf_w))[0][:, 4:5]
            temp += Gauss_w[k] * tau/2 * ((Tmesh[-1]-inter_t).pow(-alpha)*(uf_xx + uf_yy + uf_zz + uf_ww))

    temp_sum += temp 
    geom = torch.cat([Tmesh[-1] * torch.ones_like(x1), x1, x2, x3, x4], dim=1)
    geom.requires_grad = True
    u = model(geom)
    du = torch.autograd.grad(u, geom, create_graph=True, grad_outputs=torch.ones_like(u))
    u_x = du[0][:, 1:2]; u_y = du[0][:, 2:3]; u_z = du[0][:, 3:4]; u_w = du[0][:, 4:5];
    u_xx = torch.autograd.grad(u_x, geom, create_graph=True, grad_outputs=torch.ones_like(u_x))[0][:, 1:2]
    u_yy = torch.autograd.grad(u_y, geom, create_graph=True, grad_outputs=torch.ones_like(u_y))[0][:, 2:3]
    u_zz = torch.autograd.grad(u_z, geom, create_graph=True, grad_outputs=torch.ones_like(u_z))[0][:, 3:4]
    u_ww = torch.autograd.grad(u_w, geom, create_graph=True, grad_outputs=torch.ones_like(u_w))[0][:, 4:5]
    f_loss = -(u_xx + u_yy + u_zz + u_ww) - function_phi(geom) + temp_sum
    f_loss = f_loss.pow(2).mean()

    
    p_bound = torch.cat([torch.rand(b_p, 1) * T, 
                         torch.rand(b_p, 1) * (x_max[0] - x_min[0]) + x_min[0], 
                         torch.rand(b_p, 1) * (x_max[1] - x_min[1]) + x_min[1],
                         torch.rand(b_p, 1) * (x_max[2] - x_min[2]) + x_min[2],
                         torch.rand(b_p, 1) * (x_max[3] - x_min[3]) + x_min[3]], dim=1)
    bc_loss = torch.zeros(b_p).pow(2).mean()
    for dim in range(4):
        p_l = p_bound.clone()
        p_l[:, dim+1:dim+2] = x_min[dim] * torch.ones(b_p, 1)
        p_r = p_bound.clone()
        p_r[:, dim+1:dim+2] = x_max[dim] * torch.ones(b_p, 1)   
        bc_loss += ((model(p_l) - exact_solution(p_l)).pow(2).mean() 
                    + (model(p_r) - exact_solution(p_r)).pow(2).mean())

    init_p = torch.cat([torch.zeros_like(x1), x1, x2, x3, x4], dim=1)
    u_init = model(init_p)
    ic_loss = (u_init - exact_solution(init_p)).pow(2).mean()

    loss = f_loss + bc_loss + ic_loss 
    #+ lam/2 * torch.sum(model.layers.layer_2.weight).pow(2).sqrt()
    
    
    #if step%100 == 0:   
    #   print('function loss is:', f_loss, 'boundary loss is:', bc_loss, 'initial loss is:', ic_loss)

    return loss

layers = [5] + [32] * 3 + [1]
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
    X = torch.rand(10*N)
    
    losses = []
    pred_loss = []
    number = 0
    min_loss = 0.5 
    df = pd.DataFrame(columns=['time', 'step','train loss', 'pred loss','L_2 relative error'])
    new_file = "fpinn"
    file_name = f"{new_file}_3D{alpha}_{N}.csv"
    df.to_csv(file_name, index=False)
    pth_dict = f"{new_file}_3D{alpha}_{N}.pth"
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    number += 1
    for i in range(30000):
    
        number = torch.multinomial(X, num_samples=N, replacement=False) 
        value, indice = torch.sort(X[number]* (x_max[0] - x_min[0]) + x_min[0])
        x1 = value.reshape(-1, 1)
        number = torch.multinomial(X, num_samples=N, replacement=False)
        value, indice = torch.sort(X[number]* (x_max[1] - x_min[1]) + x_min[1])
        x2 = value.reshape(-1, 1)
        number = torch.multinomial(X, num_samples=N, replacement=False)
        value, indice = torch.sort(X[number]* (x_max[2] - x_min[2]) + x_min[2])
        x3 = value.reshape(-1, 1)
        number = torch.multinomial(X, num_samples=N, replacement=False)
        value, indice = torch.sort(X[number]* (x_max[3] - x_min[3]) + x_min[3])
        x4 = value.reshape(-1, 1)
        model.train()
        optimizer.zero_grad()
        error = loss(model, x1, x2, x3, x4, Tmesh, b_p, x_min, x_max, i)
        error.backward()
        optimizer.step()
        with torch.no_grad():
            model.eval()
            x = torch.linspace(0, T, 100).reshape(-1, 1) 
            pred_y = model(torch.cat([T * torch.ones_like(x), x, x, x, x], dim=1))
            exact_y = exact_solution(torch.cat([T * torch.ones_like(x), x, x, x, x], dim=1))
            err_test = torch.linalg.norm(pred_y - exact_y) / torch.linalg.norm(exact_y)
            err_f = (pred_y - exact_y).pow(2).mean()
    
            
        if err_test < min_loss:
            min_loss = err_test
            print('Step: %d, Loss: %.5e, L_2 relative error: %.5e' % (i, error.item(), err_test.detach().cpu().numpy().item()), flush=True)
            torch.save(model.state_dict(), pth_dict)
                
        if i % 1000 == 0 or i == 30000 - 1:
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

