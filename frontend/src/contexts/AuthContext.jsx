import React, { createContext, useContext, useState, useEffect } from 'react';

const AuthContext = createContext();

export const useAuth = () => {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
};

export const AuthProvider = ({ children }) => {
  const [user, setUser] = useState(null);
  const [token, setToken] = useState(localStorage.getItem('token'));
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    // Check if user is logged in on app start
    if (token) {
      // In a real app, you'd verify the token with the backend
      setUser({ email: 'demo@trustlens.com', full_name: 'Demo User' });
    }
    setLoading(false);
  }, [token]);

  const login = async (email, password) => {
    try {
      // Try to call backend first
      const response = await fetch('http://localhost:8000/auth/login', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ email, password }),
      });

      if (response.ok) {
        const data = await response.json();
        const mockToken = 'mock_jwt_token';
        setToken(mockToken);
        setUser({ email, full_name: 'Demo User' });
        localStorage.setItem('token', mockToken);
        return { success: true };
      } else {
        return { success: false, error: 'Invalid credentials' };
      }
    } catch (error) {
      // If backend is not running, use mock authentication
      console.log('Backend not available, using mock authentication');
      const mockToken = 'mock_jwt_token';
      setToken(mockToken);
      setUser({ email, full_name: 'Demo User' });
      localStorage.setItem('token', mockToken);
      return { success: true };
    }
  };

  const register = async (email, password, fullName) => {
    try {
      const response = await fetch('http://localhost:8000/auth/register', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ email, password, full_name: fullName }),
      });

      if (response.ok) {
        const data = await response.json();
        const mockToken = 'mock_jwt_token';
        setToken(mockToken);
        setUser({ email, full_name: fullName });
        localStorage.setItem('token', mockToken);
        return { success: true };
      } else {
        return { success: false, error: 'Registration failed' };
      }
    } catch (error) {
      // If backend is not running, use mock authentication
      console.log('Backend not available, using mock authentication');
      const mockToken = 'mock_jwt_token';
      setToken(mockToken);
      setUser({ email, full_name: fullName });
      localStorage.setItem('token', mockToken);
      return { success: true };
    }
  };

  const logout = () => {
    setUser(null);
    setToken(null);
    localStorage.removeItem('token');
  };

  const value = {
    user,
    token,
    login,
    register,
    logout,
    loading,
  };

  return (
    <AuthContext.Provider value={value}>
      {children}
    </AuthContext.Provider>
  );
};
