
import numpy as np
import matplotlib.pyplot as plt

### TODO Così com'è non può essere data ad una rete

def f_cosine_annealing_decr(n_epoche_tot):

    lr_max_iniziale = 1e-3     # Learning rate massimo iniziale
    lr_minimo = 1e-7           # Learning rate minimo
    numero_cicli = 10          # Numero di cicli (epoche totali = n_epoche_restart * numero_cicli)
    # n_epoche_restart = 10      # Numero di epoche per ogni ciclo di restart
    n_epoche_restart = int(np.floor(n_epoche_tot / numero_cicli))
    fattore_decadimento = 0.7  # Fattore di decadimento per eta_max (più piccolo, più decade velocemente)
    
    # Creiamo un array per le epoche
    epochs = np.arange(n_epoche_restart * numero_cicli)
    learning_rates = np.zeros_like(epochs, dtype=float)
    
    # Calcoliamo il learning rate con i restart e il decadimento del massimo
    lr_max = lr_max_iniziale  # Learning rate massimo iniziale
    for i in range(numero_cicli):
        inizio = i * n_epoche_restart
        fine = inizio + n_epoche_restart
        n_epoca_corrente = np.arange(n_epoche_restart)
        
        # Calcoliamo il learning rate per questo ciclo
        learning_rates[inizio:fine] = lr_minimo + 0.5 * (lr_max - lr_minimo) * (1 + np.cos(np.pi * n_epoca_corrente / n_epoche_restart))
        
        # Dopo ogni ciclo, riduciamo lr_max
        lr_max *= fattore_decadimento

    return learning_rates

lr = f_cosine_annealing_decr(200)

plt.plot(lr)
plt.show()
plt.close()
