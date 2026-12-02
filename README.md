# hour-detective

## V1
v1 Regressor tree built by me from scratch.
I wanted to learn a little about ML so I built this regressor. 
To run it you need a `train.csv` and `test.csv` files in same dir as the `predict.py` file and run `python predict.py`, it will output `predictions.csv`.
I have ran it with different depths and leaf sizes and found depth 5 and size 20 works well. 

![graph](output.png)

## V2
For this I wanted to do it right so I spoke with a friend that does data science in a competitive setting. He suggested I use XGBoost which looked cool. He also explained why and how to clean up the data. After implementing his suggestions I played around with the different knobs I get with XGBoost. I tuned a good number of knobs with grid search.

![tuning](tuning.png)
