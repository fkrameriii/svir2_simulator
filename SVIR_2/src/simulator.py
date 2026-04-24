import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt


# Define the simulation function
def model_simulation(y, t, alpha, alpha_prime, beta_a, beta_c, beta_v, delta, epsilon, gamma, upsilon, upsilon_prime):
    
    Sc, Sa, Vc, Va, Ic, Ia, Rc, Ra, Sba, Vba, Iba, Rba, Sbc, Vbc, Ibc, Rbc = y
    
    # Differential equations for the SVIR-squared model
    dScdt = (alpha_prime * Sa * (Sc + Vc + Ic + Rc)) - (beta_c * Sc * (Ia + Ic)) - (upsilon * Sc) - (alpha * Sc * (Sa + Va + Ia + Ra))
    dSadt = (alpha * Sc * (Sa + Va + Ia + Ra)) - (beta_a * Sa * (Ia + Ic)) - (upsilon_prime * Sa) - (alpha_prime * Sa * (Sc + Vc + Ic + Rc))
    dVcdt = (alpha_prime * Va * (Sc + Vc + Ic + Rc)) + (upsilon * Sc) - (beta_v * (1 - epsilon) * Vc * (Ia + Ic)) - (alpha * Vc * (Sa + Va + Ia + Ra))
    dVadt = (alpha * Vc * (Sa + Va + Ia + Ra)) + (upsilon_prime * Sa) - (beta_v * (1 - epsilon) * Va * (Ia + Ic)) - (alpha_prime * Va * (Sc + Vc + Ic + Rc))
    dIcdt = (beta_c * Sc * (Ia + Ic)) + (beta_v * (1 - delta) * (1 - epsilon) * Vc * (Ia + Ic)) - (gamma * Ic)
    dIadt = (beta_a * Sa * (Ia + Ic)) + (beta_v * delta * (1 - epsilon) * Vc * (Ia + Ic)) + (beta_v * (1 - epsilon) * Va * (Ia + Ic)) - (gamma * Ia)
    dRcdt = (gamma * Ic) + (alpha_prime * Ra * (Sc + Vc + Ic + Rc)) - (alpha * Rc * (Sa + Va + Ia + Ra))
    dRadt = (gamma * Ia) + (alpha * Rc * (Sa + Va + Ia + Ra)) - (alpha_prime * Ra * (Sc + Vc + Ic + Rc))
    
    #Differential equations for the default comparison SVIR model with beta_antagonistic
    dSbadt = -upsilon_prime * Sba - beta_a * Sba * Iba
    dVbadt = upsilon_prime * Sba - beta_v * (1 - epsilon) * Vba * Iba
    dIbadt = beta_a * Sba * Iba + beta_v * (1 - epsilon) * Vba * Iba - gamma * Iba
    dRbadt = gamma * Iba
    
    #Differential equations for the default comparison SVIR model with beta_compliant
    dSbcdt = -upsilon * Sbc - beta_c * Sbc * Ibc
    dVbcdt = upsilon * Sbc - beta_v * (1 - epsilon) * Vbc * Ibc
    dIbcdt = beta_c * Sbc * Ibc + beta_v * (1 - epsilon) * Vbc * Ibc - gamma * Ibc
    dRbcdt = gamma * Ibc
    
    return [dScdt, dSadt, dVcdt, dVadt, dIcdt, dIadt, dRcdt, dRadt, dSbadt, dVbadt, dIbadt, dRbadt, dSbcdt, dVbcdt, dIbcdt, dRbcdt]



# Prompt user for selected output graph
print("Select from the following options:")
print("1: SVIR-squared full graph")
print("2: SVIR default with beta antagonist")
print("3: SVIR default with beta compliant")
print("4: Infection curves only")

user_choice = input()
int_choice = int(user_choice)


# Define states with initial values

# Starting states for SVIR-squared model
Sc0 = 0.495   # Susceptible/compliant population
Sa0 = 0.495   # Susceptible/antagonistic population
Vc0 = 0.00   # Vaccinated/compliant population
Va0 = 0.00   # Vaccinated/antagonistic population
Ic0 = 0.005   # Infectious/compliant population
Ia0 = 0.005   # Infectious/antagonistic population
Rc0 = 0.00   # Recovered/compliant population
Ra0 = 0.00   # Recovered/antagonistic population

# Starting states for the default comparison SVIR model with beta antagonistic
S0 = 0.99   # Susceptible
V0 = 0.00   # Vaccinated
I0 = 0.01   # Infectious
R0 = 0.00   # Recovered

# Starting states for the default comparison SVIR model with beta compliant
S1 = 0.99   # Susceptible
V1 = 0.00   # Vaccinated
I1 = 0.01   # Infectious
R1 = 0.00   # Recovered

y0 = [Sc0, Sa0, Vc0, Va0, Ic0, Ia0, Rc0, Ra0, S0, V0, I0, R0, S1, V1, I1, R1]   # Declare an array for the state variables


# Define coefficients
alpha = 0.2         # Probability of susceptible becoming antagonistic
alpha_prime = 0.8   # Probability of antagonist reverting back to susceptible
beta_a = 1          # Transmission probability for antagonistic individuals
beta_c = 0.25        # Transmission probability for susceptible individuals
beta_v = 0.25          # Transmission probability for vaccinated individuals
delta = 0.5         # Likelihood of becoming antagonistic after waning immunity
epsilon = 0.5       # Vaccine efficacy
gamma = 0.1         # Recovery rate
upsilon = 0.0       # Willing vaccination rate
upsilon_prime = 0.0 # Compulsory vaccination rate


# Time vector
t = np.linspace(0, 100, 100)


# Run simulation
simulation_results = odeint(model_simulation, y0, t, args=(alpha, alpha_prime, beta_a, beta_c, beta_v, delta, epsilon, gamma, upsilon, upsilon_prime))

Sc, Sa, Vc, Va, Ic, Ia, Rc, Ra, Sba, Vba, Iba, Rba, Sbc, Vbc, Ibc, Rbc = simulation_results.T

# Output the data from the SVIR-squared model in text format
print("Output for Experimental Model")
print("Infectious Antagonist curve", Ia)
print("Infectious Compliant curve", Ic)
print("Combined Infectious curve", Ia + Ic)
print("Combined Recovered curve", Ra + Rc)

# Output the data from the comparison SVIR with Beta Antagonist
print("Infectious curve - Beta a", Iba)
print("Recovered curve - Beta a", Rba)

# Output the data from the comparison SVIR with Beta Compliant
print("Infectious curve - Beta c", Ibc)
print("Recovered curve - Beta c", Rbc)

# Plot the results based on user selection
plt.figure(figsize = (10, 6))

if int_choice == 1:
    plt.plot(t, Sc, label = 'Susceptible/Compliant', linestyle = 'dashed')
    plt.plot(t, Sa, label = 'Susceptible/Antagonist', linestyle = 'dashed')
    plt.plot(t, Vc, label = 'Vaccinated/Compliant', linestyle = 'dashdot')
    plt.plot(t, Va, label = 'Vaccinated/Antagonist', linestyle = 'dashdot')
    plt.plot(t, Ic, label = 'Infectious/Compliant', linestyle = 'solid')
    plt.plot(t, Ia, label = 'Infectious/Antagonist', linestyle = 'solid')
    plt.plot(t, Rc, label = 'Recovered/Compliant', linestyle = 'dotted')
    plt.plot(t, Ra, label = 'Recovered/Antagonist', linestyle = 'dotted')
elif int_choice == 2:
    plt.plot(t, Sba, label = 'Susceptible', linestyle = 'dashed')
    plt.plot(t, Vba, label = 'Vaccinated', linestyle = 'dashdot')
    plt.plot(t, Iba, label = 'Infectious', linestyle = 'solid')
    plt.plot(t, Rba, label = 'Recovered', linestyle = 'dotted')
elif int_choice == 3:
    plt.plot(t, Sbc, label = 'Susceptible', linestyle = 'dashed')
    plt.plot(t, Vbc, label = 'Vaccinated', linestyle = 'dashdot')
    plt.plot(t, Ibc, label = 'Infectious', linestyle = 'solid')
    plt.plot(t, Rbc, label = 'Recovered', linestyle = 'dotted')
elif int_choice == 4:
    plt.plot(t, Ic, label = 'Infectious/Compliant', linestyle = 'dashed')
    plt.plot(t, Ia, label = 'Infectious/Antagonist', linestyle = 'dashed')
    plt.plot(t, (Ic + Ia), label = 'Combined Curves', linestyle = 'solid')
    plt.plot(t, Iba, label = 'SVIR Comp - Beta A', linestyle = 'dotted')
    plt.plot(t, Ibc, label = 'SVIR Comp - Beta C', linestyle = 'dashdot')
else:
    plt.plot(t, Ic, label = 'Infectious/Compliant', linestyle = 'dashed')
    plt.plot(t, Ia, label = 'Infectious/Antagonist', linestyle = 'dashed')
    plt.plot(t, (Ic + Ia), label = 'Combined Curves', linestyle = 'solid')
    plt.plot(t, Iba, label = 'SVIR Comp - Beta A', linestyle = 'dotted')
    plt.plot(t, Ibc, label = 'SVIR Comp - Beta C', linestyle = 'dashdot')

plt.xlabel('Time (days)')
plt.ylabel('Proportion of Population')
plt.title('Model Simulation')
plt.legend()
plt.grid(True)
plt.show()
