import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# -----------------------------
# LOAD DATASET
# -----------------------------
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df['species'] = iris.target
df['species_name'] = df['species'].map({
    0: 'Setosa',
    1: 'Versicolor',
    2: 'Virginica'
})

# -----------------------------
# SPLIT DATA
# -----------------------------
X = df[iris.feature_names]
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# TRAIN MODEL
# -----------------------------
model = RandomForestClassifier()

model.fit(X_train, y_train)

# -----------------------------
# EVALUATION
# -----------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

# -----------------------------
# STREAMLIT APP
# -----------------------------
st.title("IRIS SPECIES CLASSIFICATION")

st.write("Interactive dashboard for iris flower classification")

# -----------------------------
# METRICS
# -----------------------------
st.header("Model Metrics")

col1, col2 = st.columns(2)

with col1:
    st.metric("Accuracy", f"{accuracy:.2f}")
    st.metric("Precision", f"{precision:.2f}")

with col2:
    st.metric("Recall", f"{recall:.2f}")
    st.metric("F1 Score", f"{f1:.2f}")

# -----------------------------
# USER INPUT
# -----------------------------
st.header("Predict Flower Species")

sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.0)
sepal_width = st.slider("Sepal Width", 2.0, 5.0, 3.0)
petal_length = st.slider("Petal Length", 1.0, 7.0, 4.0)
petal_width = st.slider("Petal Width", 0.1, 3.0, 1.0)

input_data = [[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]]

prediction = model.predict(input_data)

species_dict = {
    0: 'Setosa',
    1: 'Versicolor',
    2: 'Virginica'
}

predicted_species = species_dict[prediction[0]]

st.success(f"Predicted Species: {predicted_species}")

# -----------------------------
# 3D SCATTER PLOT
# -----------------------------
st.header("3D Scatter Plot")

new_sample = pd.DataFrame({
    iris.feature_names[0]: [sepal_length],
    iris.feature_names[1]: [sepal_width],
    iris.feature_names[2]: [petal_length],
    iris.feature_names[3]: [petal_width],
    'species_name': ['New Sample']
})

plot_df = pd.concat([
    df[[iris.feature_names[0],
        iris.feature_names[1],
        iris.feature_names[2],
        'species_name']],
    new_sample[[iris.feature_names[0],
                iris.feature_names[1],
                iris.feature_names[2],
                'species_name']]
])

fig = px.scatter_3d(
    plot_df,
    x=iris.feature_names[0],
    y=iris.feature_names[1],
    z=iris.feature_names[2],
    color='species_name'
)

st.plotly_chart(fig)

# -----------------------------
# HISTOGRAM
# -----------------------------
st.header("Histogram")

hist = px.histogram(
    df,
    x='petal length (cm)',
    color='species_name'
)

st.plotly_chart(hist)

# -----------------------------
# SCATTER MATRIX
# -----------------------------
st.header("Scatter Matrix")

scatter = px.scatter_matrix(
    df,
    dimensions=iris.feature_names,
    color='species_name'
)

st.plotly_chart(scatter)
