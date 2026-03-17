#!/usr/bin/env python
# coding: utf-8

# In[1]:


from sklearn.cluster import KMeans
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
# get_ipython().run_line_magic('matplotlib', 'inline')
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


# In[2]:


df=pd.read_csv("Pract.csv")
df


# In[3]:


plt.scatter(df.Age,df.Salary)
plt.show()


# In[4]:


X=df[['Age']]
X


# In[5]:


Y=df['Salary']
Y


# In[6]:


model=LinearRegression()


# In[7]:


model.fit(X,Y)


# In[122]:


model.predict([[29]])


# In[123]:


model.predict([[25]])


# In[125]:


model.predict([[46]])


# In[126]:


model.predict([[50]])


# In[128]:


model.score(X,Y)


# In[129]:


model.coef_


# In[130]:


model.intercept_


# In[144]:


plt.scatter(X,Y)
plt.show()


# In[8]:


Predicted_salary=model.predict(df[['Age']])
score=model.score(X,Y)


# In[11]:


import pandas as pd
df1=pd.DataFrame({"Age":df['Age'],"Predicted Salary": Predicted_salary})
df1


# In[23]:


import matplotlib.pyplot as plt
plt.bar(df1['Age'],df1["Predicted Salary"])
plt.title("Salary Prediction Dashboard")
plt.xlabel("Age")
plt.ylabel("Predicted Salary")
plt.show()


# In[24]:


print("Model Score(R^2):", score)


# In[18]:


import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from IPython.display import display
#Examplle Prediction
Predicted_salary=model.predict(df[['Age']])
score=model.score(X,Y)
df1=pd.DataFrame({"Age":df['Age'],"Actual Slary": Y, "Predicted Salary": Predicted_salary})
# Show Score
print("Model Score:",score)
#show Graph
# Dashboard Title
st.title("Salary Prediction Dashboard")

# Show predictions
st.subheader("Predictions")
df = pd.DataFrame({
    "Age":df1['Age'],
    "Predicted Salary":"Predicted_salary"
})
st.table(df1)

# Show score
st.subheader("Model Score")
st.write(score)

# Graph
fig, ax = plt.subplots()
ax.scatter(df1['Age'],df1["Predicted Salary"])
ax.plot(df['Age'],model.predict(df[['Age']]))
ax.set_xlabel("Age")
ax.set_ylabel("Salary")

st.pyplot(fig)


# In[19]:


# get_ipython().system('pip install ipython')


# In[ ]:




