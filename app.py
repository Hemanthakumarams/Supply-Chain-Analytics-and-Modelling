import streamlit as st
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
import glob
import os

# Load the trained model
model = joblib.load('lgb_model.pkl')


# Define the login function
def login(username, password):
    if username == "admin" and password == "password":
        return True
    return False


# Define the prediction function
def predict_order_delivery_risk(input_data):
    input_df = pd.DataFrame([input_data])
    le = LabelEncoder()
    input_df = input_df.apply(le.fit_transform)
    prediction = model.predict(input_df)
    return prediction



# Function to display plots from the 'images' directory
def display_plots():
    st.title('Visualization Plots')
    plot_files = os.listdir('images')
    for file in plot_files:
        if file.endswith('.png'):
            st.image(os.path.join('images', file))
        elif file.endswith('.html'):
            with open(os.path.join('images', file), 'r') as f:
                html_string = f.read()
                st.components.v1.html(html_string, height=600)



# Streamlit application
def main():
    st.title("SUPPLY CHAIN ANALYTICS & MODELING (LIGHTGBM & RNN)")
    st.image("coverpage.png")
    if 'login' not in st.session_state:
        st.session_state.login = False

    if not st.session_state.login:
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.button("Login"):
            if login(username, password):
                st.session_state.login = True
                st.success("Login successful!")
            else:
                st.error("Invalid username or password")

    if st.session_state.login:
        st.sidebar.title("Input Data")
        input_data = {
            'Type': st.sidebar.selectbox('Type', ['Consumer', 'Corporate']),
            'Benefit per order': st.sidebar.number_input('Benefit per order', min_value=0),
            'Sales per customer': st.sidebar.number_input('Sales per customer', min_value=0),
            'Delivery Status': st.sidebar.selectbox('Delivery Status', ['Late', 'On Time']),
            'Late_delivery_risk': st.sidebar.number_input('Late delivery risk', min_value=0, max_value=1),
            'Category Name': st.sidebar.text_input('Category Name'),
            'Customer City': st.sidebar.text_input('Customer City'),
            'Customer Country': st.sidebar.text_input('Customer Country'),
            'Customer Segment': st.sidebar.text_input('Customer Segment'),
            'Customer State': st.sidebar.text_input('Customer State'),
            'Customer Zipcode': st.sidebar.text_input('Customer Zipcode'),
            'Department Name': st.sidebar.text_input('Department Name'),
            'Latitude': st.sidebar.number_input('Latitude', format="%.4f"),
            'Longitude': st.sidebar.number_input('Longitude', format="%.4f"),
            'Market': st.sidebar.text_input('Market'),
            'Order City': st.sidebar.text_input('Order City'),
            'Order Country': st.sidebar.text_input('Order Country'),
            'order date (DateOrders)': st.sidebar.date_input('Order date (DateOrders)'),
            'Order Id': st.sidebar.number_input('Order Id', min_value=0),
            'Order Item Cardprod Id': st.sidebar.number_input('Order Item Cardprod Id', min_value=0),
            'Order Item Discount': st.sidebar.number_input('Order Item Discount', min_value=0),
            'Order Item Discount Rate': st.sidebar.number_input('Order Item Discount Rate', min_value=0.0,
                                                                format="%.2f"),
            'Order Item Product Price': st.sidebar.number_input('Order Item Product Price', min_value=0),
            'Order Item Quantity': st.sidebar.number_input('Order Item Quantity', min_value=0),
            'Order Region': st.sidebar.text_input('Order Region'),
            'Order State': st.sidebar.text_input('Order State'),
            'Order Zipcode': st.sidebar.text_input('Order Zipcode'),
            'Product Description': st.sidebar.text_input('Product Description'),
            'Product Image': st.sidebar.text_input('Product Image'),
            'Product Status': st.sidebar.text_input('Product Status'),
            'shipping date (DateOrders)': st.sidebar.date_input('Shipping date (DateOrders)'),
            'Shipping Mode': st.sidebar.selectbox('Shipping Mode', ['Standard', 'Express'])
        }

        if st.button("Predict"):
            prediction = predict_order_delivery_risk(input_data)
            result = "Order delivery risk high" if prediction[0] == 1 else "No Order delivery risk"
            color = "red" if prediction[0] == 1 else "green"
            st.markdown(f"<h1 style='color: {color};'>{result}</h1>", unsafe_allow_html=True)

        if st.sidebar.button("View Graph"):
            display_plots()

    st.markdown("""
    # Supply Chain Analytics & Modeling
    Welcome to the Supply Chain Analytics & Modeling application. This tool helps you predict the risk of late deliveries based on various features of your order. You can input the details in the sidebar and get a prediction.

    ## Features
    - **Type**: Type of the order (Consumer/Corporate).
    - **Benefit per order**: Benefit gained per order.
    - **Sales per customer**: Sales generated per customer.
    - **Delivery Status**: Status of the delivery (Late/On Time).
    - **Late delivery risk**: Risk factor of late delivery.
    - **Category Name**: Name of the product category.
    - **Customer City**: City of the customer.
    - **Customer Country**: Country of the customer.
    - **Customer Segment**: Segment to which the customer belongs.
    - **Customer State**: State of the customer.
    - **Customer Zipcode**: Zip code of the customer.
    - **Department Name**: Name of the department handling the order.
    - **Latitude**: Latitude coordinate of the delivery location.
    - **Longitude**: Longitude coordinate of the delivery location.
    - **Market**: Market segment of the order.
    - **Order City**: City from where the order is placed.
    - **Order Country**: Country from where the order is placed.
    - **Order date (DateOrders)**: Date on which the order was placed.
    - **Order Id**: Unique identifier of the order.
    - **Order Item Cardprod Id**: Product ID of the item ordered.
    - **Order Item Discount**: Discount given on the item.
    - **Order Item Discount Rate**: Discount rate applied on the item.
    - **Order Item Product Price**: Price of the item ordered.
    - **Order Item Quantity**: Quantity of the item ordered.
    - **Order Region**: Region of the order placement.
    - **Order State**: State of the order placement.
    - **Order Zipcode**: Zip code of the order placement.
    - **Product Description**: Description of the product.
    - **Product Image**: Image URL of the product.
    - **Product Status**: Availability status of the product.
    - **Shipping date (DateOrders)**: Date on which the order is shipped.
    - **Shipping Mode**: Mode of shipping (Standard/Express).

    ## About
    This application is developed to help businesses in the supply chain industry to analyze and predict potential delays in their deliveries. By leveraging machine learning models, it provides insights into various factors that could contribute to late deliveries, enabling proactive measures to mitigate risks.

    ## Contact
    For more information or support, please contact our team at support@supplychainanalytics.com.
    """)

    # HTML footer
    st.markdown("""
    <footer style='position: fixed; bottom: 0; width: 100%; background-color: #f1f1f1; text-align: center; padding: 10px;'>
        <p>Supply Chain Analytics & Modeling © 2024. All Rights Reserved.</p>
    </footer>
    """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()
