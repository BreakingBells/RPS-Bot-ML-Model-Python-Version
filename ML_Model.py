import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import os

def one_hot(move):
    if move == "r":
        return [1, 0, 0]
    if move == "p":
        return [0, 1, 0]
    if move == "s":
        return [0, 0, 1]

def build_dataset(history):
    X = []
    y = []
    for i in range(len(history) - 2):
        prev2 = one_hot(history[i])
        prev1 = one_hot(history[i + 1])
        nxt = history[i + 2]
        X.append(prev2 + prev1)
        y.append(nxt)
    return np.array(X), np.array(y)

def counter(move):
    if move == 0:
        return 1
    if move == 1:
        return 2
    if move == 2:
        return 0

def decode(n):
    return ["r","p","s"][n]

def encode(m):
    return {"r":0,"p":1,"s":2}[m]

if not os.path.exists("history.csv"):
    with open("history.csv","w") as f:
        f.write("user_move\n")

df = pd.read_csv("history.csv")
history = df["user_move"].tolist()

print("Rock Paper Scissors (r/p/s). Type q to quit.")

while True:
    user = input("Your move: ").lower()
    if user == "q":
        break
    if user not in ["r","p","s"]:
        print("Invalid move.")
        continue

    history.append(user)
    pd.DataFrame({"user_move":history}).to_csv("history.csv",index=False)

    if len(history) < 3:
        print("Computer chose randomly.")
        comp = np.random.choice(["r","p","s"])
        if comp == user:
            print("Tie.")
        elif (user=="r" and comp=="s") or (user=="p" and comp=="r") or (user=="s" and comp=="p"):
            print("You win.")
        else:
            print("You lose.")
        print()
        continue

    X, y = build_dataset(history)
    y_num = np.array([encode(m) for m in y])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_num, test_size=0.2, random_state=42
    )

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_pred)

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)

    model = rf if rf_acc >= lr_acc else lr

    prev2 = one_hot(history[-3])
    prev1 = one_hot(history[-2])
    X_input = np.array(prev2 + prev1).reshape(1, -1)
    predicted = model.predict(X_input)[0]

    comp = counter(predicted)
    comp_move = decode(comp)

    print("Computer predicted you would pick:", decode(predicted))
    print("Computer chose:", comp_move)

    if comp_move == user:
        print("Tie.")
    elif (user=="r" and comp_move=="s") or (user=="p" and comp_move=="r") or (user=="s" and comp_move=="p"):
        print("You win.")
    else:
        print("You lose.")
    print()
