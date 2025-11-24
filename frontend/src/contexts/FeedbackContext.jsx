import React, { createContext, useContext, useState, useCallback } from 'react';

const FeedbackContext = createContext();

export const useFeedback = () => {
  const context = useContext(FeedbackContext);
  if (!context) {
    throw new Error('useFeedback must be used within a FeedbackProvider');
  }
  return context;
};

export const FeedbackProvider = ({ children }) => {
  const [feedbackData, setFeedbackData] = useState({});

  const submitFeedback = async (submissionId, verdictAgreement, reason = '') => {
    try {
      const response = await fetch('http://localhost:8000/feedback', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${localStorage.getItem('token')}`,
        },
        body: JSON.stringify({
          submission_id: submissionId,
          verdict_agreement: verdictAgreement,
          reason: reason,
        }),
      });

      if (response.ok) {
        // Update local state optimistically
        const currentData = feedbackData[submissionId] || { total_feedback: 0, agreed: 0, disagreed: 0 };
        const newData = {
          ...currentData,
          total_feedback: currentData.total_feedback + 1,
          agreed: verdictAgreement ? currentData.agreed + 1 : currentData.agreed,
          disagreed: !verdictAgreement ? currentData.disagreed + 1 : currentData.disagreed,
        };
        newData.consensus_percentage = newData.total_feedback > 0 
          ? (newData.agreed / newData.total_feedback) * 100 
          : 0;

        setFeedbackData(prev => ({
          ...prev,
          [submissionId]: newData,
        }));

        return { success: true };
      } else {
        return { success: false, error: 'Failed to submit feedback' };
      }
    } catch (error) {
      return { success: false, error: 'Network error' };
    }
  };

  const getFeedbackSummary = useCallback(async (submissionId) => {
    try {
      const response = await fetch(`http://localhost:8000/feedback/${submissionId}`);
      if (response.ok) {
        const data = await response.json();
        setFeedbackData(prev => ({
          ...prev,
          [submissionId]: data,
        }));
        return data;
      }
    } catch (error) {
      // If backend is not running, initialize with empty feedback data
      console.log('Backend not available for feedback, using mock data');
      const mockData = {
        total_feedback: 0,
        agreed: 0,
        disagreed: 0,
        consensus_percentage: 0
      };
      setFeedbackData(prev => ({
        ...prev,
        [submissionId]: mockData,
      }));
      return mockData;
    }
  }, []);

  const value = {
    feedbackData,
    submitFeedback,
    getFeedbackSummary,
  };

  return (
    <FeedbackContext.Provider value={value}>
      {children}
    </FeedbackContext.Provider>
  );
};
