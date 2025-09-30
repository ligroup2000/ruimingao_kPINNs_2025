# -*- coding: utf-8 -*-
"""
Created on Tue Mar 11 16:58:21 2025

@author: Marriya高
"""
import numpy as np
import torch 

class EarlyStopping:
    def __init__(self, save_path='best_work.pth', patience=500, verbose=False, delta=1e-6):
        
        self.save_path = save_path
        self.patience = patience
        self.verbose = verbose
        self.counter = 0 
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta 
        
    def __call__(self, val_loss, model):
        
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            #print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True 
            else:
                self.best_score = score
                self.save_checkpoint(val_loss, model)
                self.counter = 0
                
    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        save_path = self.save_path
        torch.save(model.state_dict(), save_path)
        self.val_loss_min = val_loss
    