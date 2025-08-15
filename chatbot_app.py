import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State

# Run only once in your environment before executing the script
nltk.download('punkt')

# Load the dataset
data = pd.read_csv('chatbot_dataset.csv')

# Ensure proper preprocessing
data['Question'] = data['Question'].apply(lambda x: ' '.join(nltk.word_tokenize(str(x).lower())))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(data['Question'], data['Answer'], test_size=0.2, random_state=42)

# Create and train model
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(X_train, y_train)

# Function to get bot response
def get_response(question):
    question = ' '.join(nltk.word_tokenize(question.lower()))
    return model.predict([question])[0]

# Initialize Dash app
app = dash.Dash(__name__)

# UI layout
app.layout = html.Div([
    html.H1("Chatbot", style={'textAlign': 'center'}),
    dcc.Textarea(
        id='user-input',
        placeholder='Type your question here...',
        style={'width': '100%', 'height': 100}
    ),
    html.Button('Submit', id='submit-button', n_clicks=0),
    html.Div(id='chatbot-output', style={'padding': '10px', 'marginTop': '20px'})
])

# Callback for chatbot
@app.callback(
    Output('chatbot-output', 'children'),
    Input('submit-button', 'n_clicks'),
    State('user-input', 'value')
)
def update_output(n_clicks, user_input):
    if n_clicks > 0 and user_input:
        response = get_response(user_input)
        return html.Div([
            html.P(f"You: {user_input}", style={'margin': '10px'}),
            html.P(f"Bot: {response}", style={
                'margin': '10px', 
                'backgroundColor': '#f0f0f0', 
                'padding': '10px', 
                'borderRadius': '5px'
            })
        ])
    return "Ask me something!"

if __name__ == '__main__':
    app.run(debug=True)