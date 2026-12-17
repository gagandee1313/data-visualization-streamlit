import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import io
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
import random
import numpy as np

# Set the title of the app
st.title("Data Handling, Visualization and Model Training App")
st.write("Upload your data file (CSV, Excel, JSON) and perform data cleaning, preprocessing, visualization, and analysis.")

# File uploader for multiple file types
uploaded_file = st.file_uploader("Upload your data file", type=["csv", "xlsx", "json"])

if uploaded_file is not None:
    # Determine file type and read data accordingly
    if uploaded_file.name.endswith('.csv'):
        data = pd.read_csv(uploaded_file)
    elif uploaded_file.name.endswith('.xlsx'):
        data = pd.read_excel(uploaded_file)
    elif uploaded_file.name.endswith('.json'):
        data = pd.read_json(uploaded_file)
    else:
        st.error("Unsupported file format.")
    
    st.write("Data Preview:")
    st.dataframe(data.head())

    # Data cleaning options
    with st.expander("Data Cleaning Options", expanded=True):
        clean_option = st.multiselect(
            "Select cleaning options:",
            options=[
                "Remove Duplicates", 
                "Fill Missing Values", 
                "Drop Columns", 
                "Convert Data Types",
                "Filter Rows", 
                "Remove Outliers",
                "Convert Categorical to Numeric"
            ],
        )

        # Cleaning actions
        if "Remove Duplicates" in clean_option:
            data = data.drop_duplicates()
            st.write("Duplicates removed.")

        if "Fill Missing Values" in clean_option:
            fill_value = st.text_input("Enter fill value for missing values:")
            if fill_value:
                data.fillna(fill_value, inplace=True)
                st.write("Missing values filled with:", fill_value)

        if "Drop Columns" in clean_option:
            columns_to_drop = st.multiselect("Select columns to drop:", options=data.columns.tolist())
            if columns_to_drop:
                data.drop(columns=columns_to_drop, inplace=True)
                st.write("Dropped columns:", columns_to_drop)

        if "Convert Data Types" in clean_option:
            col_name = st.selectbox("Select column to convert:", options=data.columns.tolist())
            new_type = st.selectbox("Select new type:", options=["int", "float", "string"])
            if col_name and new_type:
                data[col_name] = data[col_name].astype(new_type)
                st.write(f"Converted {col_name} to {new_type}.")

        if "Filter Rows" in clean_option:
            filter_column = st.selectbox("Select column to filter:", options=data.columns.tolist())
            filter_condition = st.text_input("Enter filter condition (e.g., > 10):")
            if filter_condition:
                data = data.query(f"{filter_column} {filter_condition}")
                st.write("Rows filtered based on condition.")

        if "Remove Outliers" in clean_option:
            column = st.selectbox("Select column for outlier removal:", options=data.columns.tolist())
            if column:
                lower_limit = st.number_input("Lower limit:", value=data[column].quantile(0.01))
                upper_limit = st.number_input("Upper limit:", value=data[column].quantile(0.99))
                data = data[(data[column] >= lower_limit) & (data[column] <= upper_limit)]
                st.write("Outliers removed based on limits.")

        if "Convert Categorical to Numeric" in clean_option:
            cat_columns = st.multiselect("Select categorical columns to convert:", options=data.select_dtypes(include=['object']).columns.tolist())
            if cat_columns:
                for cat_column in cat_columns:
                    data[cat_column] = data[cat_column].astype('category').cat.codes
                    st.write(f"Converted {cat_column} to numeric codes.")

    # Data preprocessing options
    with st.expander("Data Preprocessing Options", expanded=True):
        preprocess_option = st.selectbox("Select preprocessing option:", ["None", "Normalization", "Standardization"])
        
        if preprocess_option == "Normalization":
            columns_to_normalize = st.multiselect("Select columns to normalize:", options=data.select_dtypes(include=['float64', 'int64']).columns.tolist())
            if columns_to_normalize:
                scaler = MinMaxScaler()
                data[columns_to_normalize] = scaler.fit_transform(data[columns_to_normalize])
                st.write("Data normalized on selected columns.")

        elif preprocess_option == "Standardization":
            columns_to_standardize = st.multiselect("Select columns to standardize:", options=data.select_dtypes(include=['float64', 'int64']).columns.tolist())
            if columns_to_standardize:
                scaler = StandardScaler()
                data[columns_to_standardize] = scaler.fit_transform(data[columns_to_standardize])
                st.write("Data standardized on selected columns.")

    # Correlation and feature extraction options
    with st.expander("Analysis Options", expanded=True):
        analysis_option = st.selectbox("Select analysis option:", ["None", "Correlation Analysis", "Feature Extraction"])
        
        if analysis_option == "Correlation Analysis":
            corr_columns = st.multiselect("Select columns for correlation analysis:", options=data.select_dtypes(include=['float64', 'int64']).columns.tolist())
            if corr_columns:
                corr_data = data[corr_columns].corr()
                st.write("Correlation Matrix:")
                st.dataframe(corr_data)
                
                # Plot heatmap of correlation matrix
                plt.figure(figsize=(10, 6))
                sns.heatmap(corr_data, annot=True, cmap="coolwarm")
                plt.title("Correlation Heatmap")
                st.pyplot(plt)

        elif analysis_option == "Feature Extraction":
            feature_columns = st.multiselect("Select columns for feature extraction:", options=data.select_dtypes(include=['float64', 'int64']).columns.tolist())
            if feature_columns:
                feature_data = pd.DataFrame()
                for col in feature_columns:
                    feature_data[f"{col}_mean"] = [data[col].mean()]
                    feature_data[f"{col}_std"] = [data[col].std()]
                    feature_data[f"{col}_min"] = [data[col].min()]
                    feature_data[f"{col}_max"] = [data[col].max()]
                st.write("Extracted Features:")
                st.dataframe(feature_data)

    # Option to download processed data
    st.subheader("Download Processed Data")
    processed_file = st.download_button(
        label="Download Processed Data",
        data=data.to_csv(index=False).encode('utf-8'),
        file_name='processed_data.csv',
        mime='text/csv'
    )

    # Visualization options
    with st.expander("Data Visualization Options", expanded=True):
        plot_option = st.selectbox(
            "Select a plot type:",
            options=["None", "Histogram", "Boxplot", "Scatterplot", "Line Plot", "Heatmap", "Pie Chart", "Violin Plot", "Bar Plot", "KDE Plot", "Pair Plot", "Strip Plot"],
        )

        plot_buffer = None  # To store the plot buffer for downloading
        plot_title = ""     # To store plot title for file naming

        if plot_option == "Histogram":
            column = st.selectbox("Select column for histogram:", options=data.columns.tolist())
            if column:
                plt.figure(figsize=(10, 6))
                sns.histplot(data[column], bins=30, kde=True)
                plt.title(f"Histogram of {column}")
                st.pyplot(plt)
                plot_title = f"Histogram_of_{column}"
                plot_buffer = io.BytesIO()
                plt.savefig(plot_buffer, format='png')  # Save to PNG buffer
                plt.close()
                plot_buffer.seek(0)

        elif plot_option == "Boxplot":
            column = st.selectbox("Select column for boxplot:", options=data.columns.tolist())
            if column:
                plt.figure(figsize=(10, 6))
                sns.boxplot(y=data[column])
                plt.title(f"Boxplot of {column}")
                st.pyplot(plt)
                plot_title = f"Boxplot_of_{column}"
                plot_buffer = io.BytesIO()
                plt.savefig(plot_buffer, format='png')  # Save to PNG buffer
                plt.close()
                plot_buffer.seek(0)

        elif plot_option == "Scatterplot":
            x_column = st.selectbox("Select X-axis column:", options=data.columns.tolist())
            y_column = st.selectbox("Select Y-axis column:", options=data.columns.tolist())
            if x_column and y_column:
                plt.figure(figsize=(10, 6))
                sns.scatterplot(data=data, x=x_column, y=y_column)
                plt.title(f"Scatterplot of {x_column} vs {y_column}")
                st.pyplot(plt)
                plot_title = f"Scatterplot_of_{x_column}_vs_{y_column}"
                plot_buffer = io.BytesIO()
                plt.savefig(plot_buffer, format='png')  # Save to PNG buffer
                plt.close()
                plot_buffer.seek(0)

        elif plot_option == "Line Plot":
            x_column = st.selectbox("Select X-axis column for line plot:", options=data.columns.tolist())
            y_column = st.selectbox("Select Y-axis column for line plot:", options=data.columns.tolist())
            if x_column and y_column:
                plt.figure(figsize=(10, 6))
                sns.lineplot(data=data, x=x_column, y=y_column)
                plt.title(f"Line Plot of {y_column} vs {x_column}")
                st.pyplot(plt)
                plot_title = f"Line_Plot_of_{y_column}_vs_{x_column}"
                plot_buffer = io.BytesIO()
                plt.savefig(plot_buffer, format='png')  # Save to PNG buffer
                plt.close()
                plot_buffer.seek(0)

        elif plot_option == "Heatmap":
            correlation_data = data.corr()  # Default heatmap for correlation
            plt.figure(figsize=(10, 6))
            sns.heatmap(correlation_data, annot=True, cmap="coolwarm")
            plt.title("Correlation Heatmap")
            st.pyplot(plt)
            plot_title = "Correlation_Heatmap"
            plot_buffer = io.BytesIO()
            plt.savefig(plot_buffer, format='png')  # Save to PNG buffer
            plt.close()
            plot_buffer.seek(0)

        elif plot_option == "Pie Chart":
            column = st.selectbox("Select column for pie chart:", options=data.columns.tolist())
            if column:
                plt.figure(figsize=(10, 6))
                data[column].value_counts().plot.pie(autopct='%1.1f%%', startangle=90)
                plt.title(f"Pie Chart of {column}")
                st.pyplot(plt)
                plot_title = f"Pie_Chart_of_{column}"
                plot_buffer = io.BytesIO()
                plt.savefig(plot_buffer, format='png')  # Save to PNG buffer
                plt.close()
                plot_buffer.seek(0)

        elif plot_option == "Violin Plot":
            column = st.selectbox("Select column for violin plot:", options=data.columns.tolist())
            if column:
                plt.figure(figsize=(10, 6))
                sns.violinplot(y=data[column])
                plt.title(f"Violin Plot of {column}")
                st.pyplot(plt)
                plot_title = f"Violin_Plot_of_{column}"
                plot_buffer = io.BytesIO()
                plt.savefig(plot_buffer, format='png')  # Save to PNG buffer
                plt.close()
                plot_buffer.seek(0)
        
        elif plot_option == "Bar Plot":
            column = st.selectbox("Select column for bar plot:", options=data.columns.tolist())
            if column:
                plt.figure(figsize=(10, 6))
                sns.countplot(data=data, x=column)
                plt.title(f"Bar Plot of {column}")
                st.pyplot(plt)

        elif plot_option == "KDE Plot":
            column = st.selectbox("Select column for KDE plot:", options=data.columns.tolist())
            if column:
                plt.figure(figsize=(10, 6))
                sns.kdeplot(data[column])
                plt.title(f"KDE Plot of {column}")
                st.pyplot(plt)

        elif plot_option == "Pair Plot":
            selected_columns = st.multiselect("Select columns for pair plot:", options=data.columns.tolist())
            if selected_columns:
                sns.pairplot(data[selected_columns])
                st.pyplot(plt)

        elif plot_option == "Strip Plot":
            column = st.selectbox("Select column for strip plot:", options=data.columns.tolist())
            if column:
                plt.figure(figsize=(10, 6))
                sns.stripplot(y=data[column])
                plt.title(f"Strip Plot of {column}")
                st.pyplot(plt)

        # Option to download the generated plot as PNG or JPEG
        if plot_buffer:
            plot_format = st.selectbox("Select format for download:", ["PNG", "JPEG"])
            download_button = st.download_button(
                label=f"Download {plot_option}",
                data=plot_buffer,
                file_name=f"{plot_title}.{plot_format.lower()}",
                mime=f"image/{plot_format.lower()}"
            )
    random_seed = 42
    random.seed(random_seed)
    np.random.seed(random_seed)
    tf.random.set_seed(random_seed)

    # Set up main header
    st.header("Model Training and Evaluation")
    with st.expander("Show Model Training and Evaluation Results"):
        # Model choice between Machine Learning and Deep Learning
        

        # Initialize variables
        model_type=None
        model = None
        metrics = {}
        X = None
        y = None
        model_type = st.selectbox("Select Learning Type", ["None","Machine Learning", "Deep Learning"])
        # Ensure data is available
        if data is not None:
            # Let the user choose the target variable
            target = st.selectbox("Select Target Variable", data.columns)
            
            # Define features and target
            X = data.drop(columns=[target])
            y = data[target]

            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_seed)

            # Machine Learning Model Selection
            if model_type == "Machine Learning":
                ml_model = st.selectbox("Choose Model", [
                    "None","Logistic Regression", "Decision Tree", "Random Forest", "Support Vector Machine", "K-Nearest Neighbors"
                ])
                # if ml_model == "None":
                #     st.error("Choose any Model to Train") 
                # else:   
                if ml_model == "Logistic Regression":
                        max_iter = st.number_input("Max Iterations", value=100)
                        model = LogisticRegression(max_iter=max_iter)
                elif ml_model == "Decision Tree":
                        max_depth = st.number_input("Max Depth", value=3)
                        model = DecisionTreeClassifier(max_depth=max_depth, random_state=random_seed)
                elif ml_model == "Random Forest":
                        n_estimators = st.number_input("Number of Estimators", value=100)
                        max_depth = st.number_input("Max Depth", value=3)
                        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=random_seed)
                elif ml_model == "Support Vector Machine":
                        C = st.number_input("Regularization Parameter (C)", value=1.0)
                        model = SVC(C=C)
                elif ml_model == "K-Nearest Neighbors":
                        n_neighbors = st.number_input("Number of Neighbors", value=5)
                        model = KNeighborsClassifier(n_neighbors=n_neighbors)

            # Deep Learning Model Selection
            elif model_type == "Deep Learning":
                dl_model=None
                dl_model = st.selectbox("Choose Model", ["None","Simple Neural Network", "!D Convolutional Neural Network (!D CNN)", "Long Short-Term Memory (LSTM)"])

                # Parameter selection
                learning_rate = st.number_input("Learning Rate", value=0.001)
                epochs = st.number_input("Number of Epochs", value=20)
                batch_size = st.number_input("Batch Size", value=32)

                # Model initialization
                if dl_model == "None":
                    st.error("Use any model")
                else:
                    if dl_model == "Simple Neural Network":
                        model = Sequential([
                            Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
                            Dense(64, activation='relu'),
                            Dense(1, activation='sigmoid')
                        ])
                    elif dl_model == "Convolutional Neural Network (CNN)":
                        model = Sequential([
                            Conv1D(32, 3, activation='relu', input_shape=(X_train.shape[1], 1)),
                            MaxPooling1D(2),
                            Flatten(),
                            Dense(64, activation='relu'),
                            Dense(1, activation='sigmoid')
                        ])
                        X_train = X_train.values.reshape(-1, X_train.shape[1], 1)
                        X_test = X_test.values.reshape(-1, X_test.shape[1], 1)
                    elif dl_model == "Long Short-Term Memory (LSTM)":
                        model = Sequential([
                            LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], 1)),
                            LSTM(32),
                            Dense(1, activation='sigmoid')
                        ])
                        X_train = X_train.values.reshape(-1, X_train.shape[1], 1)
                        X_test = X_test.values.reshape(-1, X_test.shape[1], 1)

                    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='binary_crossentropy', metrics=['accuracy'])

            # Start training with a button
            start_training = st.button("Start Training")
            # Helper for DL progress
            class ProgressCallback(tf.keras.callbacks.Callback):
                def __init__(self, progress_bar, progress_step):
                    super().__init__()
                    self.progress_bar = progress_bar
                    self.progress_step = progress_step
                    self.epoch_progress = 0

                def on_epoch_end(self, epoch, logs=None):
                    self.epoch_progress += self.progress_step
                    self.progress_bar.progress(min(int(self.epoch_progress), 100))
                
            # Initialize progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()

            # Model Training and Evaluation
            if start_training:
                if model:
                        try:
                            status_text.text("Training model...")
                            if model_type == "Machine Learning":
                                progress_bar.progress(10)
                                model.fit(X_train, y_train)
                                progress_bar.progress(50)
                                y_pred = model.predict(X_test)

                            elif model_type == "Deep Learning":
                                progress_step = 100 / epochs
                                history = model.fit(
                                    X_train, y_train,
                                    validation_data=(X_test, y_test),
                                    epochs=epochs, batch_size=batch_size,
                                    verbose=0,
                                    callbacks=[ProgressCallback(progress_bar, progress_step)]
                                )
                                y_pred = (model.predict(X_test) > 0.5).astype("int32").flatten()

                            # Calculate metrics
                            metrics['Accuracy'] = accuracy_score(y_test, y_pred)
                            metrics['Precision'] = precision_score(y_test, y_pred, average='weighted')
                            metrics['Recall'] = recall_score(y_test, y_pred, average='weighted')
                            metrics['F1 Score'] = f1_score(y_test, y_pred, average='weighted')

                            # Display metrics
                            st.subheader("Model Evaluation Metrics")
                            metrics_df = pd.DataFrame(list(metrics.items()), columns=['Metric', 'Value'])
                            st.table(metrics_df)
                            progress_bar.progress(100)

                            # Confusion Matrix
                            st.write("Confusion Matrix")
                            conf_matrix = confusion_matrix(y_test, y_pred)
                            fig, ax = plt.subplots()
                            sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", ax=ax)
                            plt.xlabel("Predicted Label")
                            plt.ylabel("True Label")
                            st.pyplot(fig)
                            
                            # Convert confusion matrix plot to download
                            conf_buffer = BytesIO()
                            # fig.savefig(conf_buffer, format="png")
                            conf_buffer.seek(0)
                            st.download_button("Download Confusion Matrix", conf_buffer, file_name="confusion_matrix.png", mime="image/png")


                            # Additional Visualization for Deep Learning
                            if model_type == "Deep Learning":
                                st.write("Training Loss and Accuracy")
                                fig, ax = plt.subplots(1, 2, figsize=(12, 4))
                                
                                ax[0].plot(history.history['loss'], label='Training Loss')
                                ax[0].plot(history.history['val_loss'], label='Validation Loss')
                                ax[0].set_title('Loss over epochs')
                                ax[0].set_xlabel('Epochs')
                                ax[0].set_ylabel('Loss')
                                ax[0].legend()

                                ax[1].plot(history.history['accuracy'], label='Training Accuracy')
                                ax[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
                                ax[1].set_title('Accuracy over epochs')
                                ax[1].set_xlabel('Epochs')
                                ax[1].set_ylabel('Accuracy')
                                ax[1].legend()

                                st.pyplot(fig)
                                # Convert metrics plot to download
                                metrics_buffer = BytesIO()
                                fig.savefig(metrics_buffer, format="png")
                                metrics_buffer.seek(0)
                                st.download_button("Download Training Metrics", metrics_buffer, file_name="training_metrics.png", mime="image/png")


                        except Exception as e:
                            st.error(f"The selected model encountered an error: {str(e)}. Please try another model or check data format.")

else:
    st.warning("Please upload a file to start.")
