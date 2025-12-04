# Adaline Model
#  OR GATE
        
errorSum =0
def _Predict_W_B(x1,x2,y,w1,w2,b,a):
    global errorSum
    if errorSum >2:
        return w1,w2,b
    else : 
        return _trainModel(x1,x2,y,w1,w2,b,a)

def _trainModel(x1,x2,y,w1,w2,b,a):
    global errorSum
    errorSum = 0 
    for i in range(len(x1)):
        y_cap = w1*x1[i] + w2*x2[i] + b
        error = (y[i]-y_cap)**2
        errorSum+=error
        w1_new = w1 + a*(y[i]-y_cap)*x1[i]
        
        w2_new = w2 + a*(y[i]-y_cap)*x2[i]
        
        b_new = b + a*(y[i]-y_cap)
        
        w1,w2,b = w1_new,w2_new,b_new
        
    return _Predict_W_B(x1, x2, y, w1, w2, b, a)
def _main():
    x1 = [1,1,-1,-1]
    x2 = [1,-1,1,-1]
    y = [1,1,1,-1]

    w1 = float(input("Enter the First Weight(w1):"))
    w2 = float(input("Enter the Second Weight(w2):"))
    b = float(input("Enter the Intercept(b1):"))
    a = float(input("Enter the Learning Rate (a):"))
    w1, w2, b = _Predict_W_B(x1, x2, y, w1, w2, b, a)

    print("\n--- Final Learned Values ---")
    print(f"New w1 = {w1:.5f}")
    print(f"New w2 = {w2:.5f}")
    print(f"New b  = {b:.5f}")

    print("\nLearned Equation:")
    print(f"y = ({w1:.5f})*x1 + ({w2:.5f})*x2 + ({b:.5f})\n")
    
    
_main()
     