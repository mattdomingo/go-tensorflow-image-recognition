package main

import (
	"encoding/json"
	"net/http"
)

func responseJSONWithCode(w http.ResponseWriter, code int, data interface{}) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(data)
}

func responseError(w http.ResponseWriter, message string, code int) {
	responseJSONWithCode(w, code, map[string]string{"error": message})
}

func responseJSON(w http.ResponseWriter, data interface{}) {
	responseJSONWithCode(w, http.StatusOK, data)
}
