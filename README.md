# E-Commerce Recommender System

A product recommendation project that turns user behaviour (views, add-to-cart, purchases) into personalized **top-5 product suggestions**, with an interactive **Streamlit** app and a **Power BI** dashboard for sales exploration.

![Streamlit demo](ECommerce%20Streamlit%20App/Screen%20Recording%202025-06-07%20180345%20(2).gif)

## Dashboard preview

![Power BI dashboard](ECommerce%20Dashboard/Screenshot%202025-06-07%20192405.png)

## Highlights

- Cleaned and explored **10,000 user-product interaction records** (1,000 users, 1,000 products).
- Converted events into interaction scores: `view = 1`, `add_to_cart = 2`, `purchase = 3`.
- Built a user-item matrix and a **user-user collaborative filtering** model using cosine similarity.
- Generated **top-5 recommendations per user**, exported to `user_recommendations.csv`.
- Served recommendations through a **Streamlit** app (pick a `user_id`, see their top 5).
- Built a **Power BI** dashboard with slicers (user, category, location, stock status) and sales/payment KPIs.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python |
| Data handling | Pandas, NumPy |
| Modelling | scikit-learn (cosine similarity) |
| Visualization | Matplotlib, Seaborn, Power BI |
| App | Streamlit |

## Dataset

- Source: public Kaggle dataset, included in this repo as `ecommerce_recommender_dataset.csv`.
- 10,000 rows, 15 columns: `user_id`, `product_id`, `product_category`, `event_type`, `event_timestamp`, `price`, `user_location`, `device_type`, `quantity`, `coupon_used`, `user_age`, `user_gender`, `product_rating`, `product_stock_status`, `payment_method`.
- `payment_method` is only filled for purchase events, so it is blank for view and add-to-cart rows. Filter to purchases when analysing payments.
- The data appears to be synthetic: event types, categories, cities and stock status are all spread almost evenly. Because of that, this project is about the **method and workflow**, not about real-world business insights.

## Approach

1. **Clean and explore:** check nulls and duplicates, review distributions, visualize interaction scores.
2. **Score interactions:** map event type to a numeric weight.
3. **User-item matrix:** pivot to users x products, keeping the highest score per pair.
4. **Similarity:** compute user-user cosine similarity.
5. **Recommend:** predict scores for unseen products from similar users, then keep the top 5 per user.
6. **Evaluate:** hold out interactions and compare predictions using RMSE.
7. **Deploy:** show the results in Streamlit and Power BI.

## Project structure

```
.
├── ECommerce Py/
│   ├── DSPR1.py                   # cleaning, EDA, model, recommendation export
│   ├── StreamlitDashboard.py      # Streamlit app
│   └── user_recommendations.csv   # top-5 recommendations per user
├── ECommerce Dashboard/
│   ├── E-Commerce Recommender.pbix
│   └── Screenshot 2025-06-07 192405.png
├── ECommerce Streamlit App/       # demo recording
├── ECommerce PPT/                 # project presentation (PDF and PPTX)
├── ecommerce_recommender_dataset.csv
└── README.md
```

## How to run

```bash
# 1. Clone the repository
git clone https://github.com/Sakshi-hub24/<repo-name>.git
cd <repo-name>

# 2. Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn streamlit

# 3. Generate recommendations (optional, output file is already included)
python "ECommerce Py/DSPR1.py"

# 4. Launch the app
cd "ECommerce Py"
streamlit run StreamlitDashboard.py
```

Run the script from the folder that contains the CSV files, or update the file path at the top of the script. To explore the dashboard, open `E-Commerce Recommender.pbix` in Power BI Desktop.

## Limitations

- The dataset is small and sparse (about 10 interactions per user and per product), so many user-product pairs have no similar-user evidence and the model falls back to low scores.
- The current evaluation is a basic RMSE check. It has not been compared against a simple baseline such as "recommend the most popular products".
- Cold-start users and new products are not handled.

## Future improvements

- Add a **popularity baseline** and evaluate with **Precision@K / Recall@K**.
- Add **content-based** and **hybrid** recommendations for cold-start users.
- Show product names, images and ratings in the app.
- Test on a real-world interaction dataset.

## Author

**Sakshi Ambali**: [LinkedIn](https://linkedin.com/in/sakshi-ambali-83b0873a4) | [GitHub](https://github.com/Sakshi-hub24)
