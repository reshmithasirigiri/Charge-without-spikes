# AI Usage Disclosure

## AI Tool Used
ChatGPT (OpenAI)

## How AI Was Used
I used ChatGPT as a support tool during the development of this assessment.

AI assistance was mainly used for:
- Understanding the assessment requirements and breaking them into smaller tasks.
- Exploring approaches for data cleaning, demand forecasting, and battery optimization.
- Understanding Python libraries, machine learning concepts, and optimization techniques.
- Troubleshooting errors and improving implementation logic.
- Reviewing validation methods and preparing project documentation.

## My Contributions
I was actively involved in the development and execution of the project. My contributions included:

- Setting up the Python environment and project structure.
- Organizing the input data and understanding the required output formats.
- Running the implementation locally and examining the generated CSV files.
- Checking data quality, missing values, and output constraints.
- Executing validation checks for forecasting and battery dispatch.
- Reviewing the results and maintaining the Git repository and project documentation.

## AI Suggestion Reviewed and Improved
During forecasting development, different prediction approaches were evaluated using chronological validation.

The machine-learning approach for P50 prediction did not perform as well as the historical baseline. Based on the validation results, the final approach used the historical baseline for P50 and a quantile regression model for P90.

This demonstrated the importance of testing suggested approaches against actual validation results instead of accepting them without verification.

## Verification
I executed the implementation locally, reviewed the generated outputs, and used validation scripts to check the results. I also reviewed the technical decisions and used AI explanations to improve my understanding of the implementation.

## Learning Outcome
This assessment helped me gain practical experience with data preprocessing, time-based demand forecasting, quantile regression, and optimization in an EV charging management problem.