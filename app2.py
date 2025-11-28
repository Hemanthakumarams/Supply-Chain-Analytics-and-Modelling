import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load the LightGBM model
model = joblib.load('lgb_model_top_10.pkl')
st.title("SUPPLY CHAIN ANALYTICS & MODELING (LIGHTGBM & RNN)")
st.image("coverpage.png")
# Create login session
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False


def login(username, password):
    # Placeholder login function
    # You can replace it with your own authentication logic
    if username == 'admin' and password == 'password':
        return True
    return False


def make_prediction(input_data):
    # Load the model and make predictions
    prediction = model.predict(input_data)
    return prediction


from EDA import ExploratoryDataAnalysis

eda = ExploratoryDataAnalysis("DataCoSupplyChainDataset.csv")


def main():
    st.title('Supply Chain Fraud Detection')

    if st.session_state.logged_in:
        st.markdown("""
            # Supply Chain Fraud Detection System

            This application is designed to help detect potential fraud in the supply chain. Using advanced machine learning techniques and a carefully curated dataset, we are able to identify suspicious activities with high accuracy.

            ## Key Features
            - **Real-time Predictions**: Make real-time predictions to detect suspected fraud in the supply chain.
            - **User Authentication**: Secure login system to ensure data privacy and integrity.
            - **Data Insights**: Gain valuable insights into the factors contributing to fraud in the supply chain.

            ### How It Works
            1. **Login**: Use your credentials to access the application.
            2. **Input Data**: Enter the required details for prediction.
            3. **Get Prediction**: The system will analyze the data and provide a prediction indicating whether the order is suspected of fraud.

            ## Contact Us
            For more information, please contact us at support@supplychainfraud.com.
        """)

        st.sidebar.title('Input Data')
        eda.run()

        # Add form for input data
        with st.sidebar.form('prediction_form'):
            order_city = st.number_input('Order City')
            latitude = st.number_input('Latitude')
            order_state = st.number_input('Order State')
            order_date = st.number_input('Order Date (DateOrders)')
            order_id = st.number_input('Order Id')
            shipping_date = st.number_input('Shipping Date (DateOrders)')
            longitude = st.number_input('Longitude')
            customer_city = st.number_input('Customer City')
            customer_zipcode = st.number_input('Customer Zipcode')
            order_country = st.number_input('Order Country')

            submitted = st.form_submit_button('Submit')

            if submitted:
                input_data = pd.DataFrame({
                    'Order City': [order_city],
                    'Latitude': [latitude],
                    'Order State': [order_state],
                    'order date (DateOrders)': [order_date],
                    'Order Id': [order_id],
                    'shipping date (DateOrders)': [shipping_date],
                    'Longitude': [longitude],
                    'Customer City': [customer_city],
                    'Customer Zipcode': [customer_zipcode],
                    'Order Country': [order_country]
                })

                prediction = make_prediction(input_data)
                if prediction == 1:
                    st.success(f'The prediction is: SUSPECTED FRAUD', icon="🚨")
                else:
                    st.success(f'The prediction is: NOT FRAUD', icon="✅")
    else:
        st.header('Login')
        username = st.text_input('Username')
        password = st.text_input('Password', type='password')
        if st.button('Login'):
            if login(username, password):
                st.session_state.logged_in = True

            else:
                st.error('Invalid username or password')

    st.markdown("""
        <footer style='text-align: center; padding: 10px;'>
        <hr>
        <p>Supply Chain Fraud Detection System © 2024</p>
        </footer>
    """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()

