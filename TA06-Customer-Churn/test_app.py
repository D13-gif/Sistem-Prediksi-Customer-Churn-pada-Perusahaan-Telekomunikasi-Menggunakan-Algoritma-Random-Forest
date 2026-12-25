import unittest

import app


class FlaskAppTests(unittest.TestCase):
    def setUp(self):
        app.app.config["TESTING"] = True
        self.client = app.app.test_client()

    def test_public_pages(self):
        for route in ("/", "/dataset", "/evaluation", "/feature-importance", "/prediction"):
            with self.subTest(route=route):
                response = self.client.get(route)
                self.assertEqual(response.status_code, 200)

    def test_valid_prediction(self):
        data = {
            "gender": "Female",
            "SeniorCitizen": "0",
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": "12",
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": "70",
            "TotalCharges": "800",
        }
        response = self.client.post("/prediction", data=data)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Hasil:", response.data)
        self.assertIn(b"Probabilitas merupakan estimasi model", response.data)

    def test_numeric_validation(self):
        data = {
            "gender": "Female",
            "SeniorCitizen": "0",
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": "999",
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": "70",
            "TotalCharges": "800",
        }
        response = self.client.post("/prediction", data=data)
        self.assertIn("rentang 0 sampai 100".encode(), response.data)

    def test_category_validation(self):
        data = {
            "gender": "Unknown",
            "SeniorCitizen": "0",
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": "12",
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": "70",
            "TotalCharges": "800",
        }
        response = self.client.post("/prediction", data=data)
        self.assertIn(b"tidak valid", response.data)


if __name__ == "__main__":
    unittest.main()
