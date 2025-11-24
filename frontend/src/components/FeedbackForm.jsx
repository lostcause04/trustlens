import React, { useState, useEffect } from 'react';
import { motion } from 'framer-motion';
import { useFeedback } from '../contexts/FeedbackContext';

const FeedbackForm = ({ submissionId }) => {
  const [feedback, setFeedback] = useState('');
  const [reason, setReason] = useState('');
  const [submitted, setSubmitted] = useState(false);
  const { submitFeedback, getFeedbackSummary, feedbackData } = useFeedback();

  useEffect(() => {
    // Load existing feedback summary
    getFeedbackSummary(submissionId);
  }, [submissionId]); // Remove getFeedbackSummary from dependencies to prevent infinite loop

  const handleFeedbackSubmit = async (agreement) => {
    const result = await submitFeedback(submissionId, agreement, reason);
    if (result.success) {
      setSubmitted(true);
      setFeedback(agreement ? 'agree' : 'disagree');
    }
  };

  const currentFeedback = feedbackData[submissionId] || {
    total_feedback: 0,
    agreed: 0,
    disagreed: 0,
    consensus_percentage: 0
  };

  return (
    <motion.div
      className="mt-6 bg-white rounded-lg border border-gray-200 p-6"
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: 0.3 }}
    >
      <h4 className="text-lg font-semibold text-gray-900 mb-4">Community Feedback</h4>
      
      {!submitted ? (
        <div className="space-y-4">
          <p className="text-gray-600">Do you agree with this analysis?</p>
          
          <div className="flex space-x-4">
            <motion.button
              onClick={() => handleFeedbackSubmit(true)}
              className="flex-1 bg-green-500 hover:bg-green-600 text-white py-2 px-4 rounded-lg font-medium transition-colors duration-200"
              whileHover={{ scale: 1.02 }}
              whileTap={{ scale: 0.98 }}
            >
              <div className="flex items-center justify-center space-x-2">
                <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                </svg>
                <span>Agree</span>
              </div>
            </motion.button>
            
            <motion.button
              onClick={() => handleFeedbackSubmit(false)}
              className="flex-1 bg-red-500 hover:bg-red-600 text-white py-2 px-4 rounded-lg font-medium transition-colors duration-200"
              whileHover={{ scale: 1.02 }}
              whileTap={{ scale: 0.98 }}
            >
              <div className="flex items-center justify-center space-x-2">
                <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                </svg>
                <span>Disagree</span>
              </div>
            </motion.button>
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Optional: Why do you agree/disagree?
            </label>
            <textarea
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              placeholder="Share your reasoning..."
              className="w-full h-20 px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent resize-none"
            />
          </div>
        </div>
      ) : (
        <motion.div
          className="text-center py-4"
          initial={{ opacity: 0, scale: 0.95 }}
          animate={{ opacity: 1, scale: 1 }}
        >
          <div className="text-green-600 font-medium mb-2">
            Thank you for your feedback!
          </div>
          <p className="text-gray-600">
            You {feedback === 'agree' ? 'agreed' : 'disagreed'} with this analysis.
          </p>
        </motion.div>
      )}

      {/* Community Consensus */}
      {currentFeedback.total_feedback > 0 && (
        <motion.div
          className="mt-6 pt-6 border-t border-gray-200"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.5 }}
        >
          <h5 className="font-medium text-gray-900 mb-3">Community Consensus</h5>
          
          <div className="grid grid-cols-3 gap-4 text-center">
            <div>
              <div className="text-2xl font-bold text-gray-900">{currentFeedback.total_feedback}</div>
              <div className="text-sm text-gray-600">Total Votes</div>
            </div>
            <div>
              <div className="text-2xl font-bold text-green-600">{currentFeedback.agreed}</div>
              <div className="text-sm text-gray-600">Agreed</div>
            </div>
            <div>
              <div className="text-2xl font-bold text-red-600">{currentFeedback.disagreed}</div>
              <div className="text-sm text-gray-600">Disagreed</div>
            </div>
          </div>

          <div className="mt-4">
            <div className="flex justify-between text-sm text-gray-600 mb-1">
              <span>Consensus</span>
              <span>{Math.round(currentFeedback.consensus_percentage)}%</span>
            </div>
            <div className="w-full bg-gray-200 rounded-full h-2">
              <motion.div
                className="bg-gradient-to-r from-red-500 via-yellow-500 to-green-500 h-2 rounded-full"
                initial={{ width: 0 }}
                animate={{ width: `${currentFeedback.consensus_percentage}%` }}
                transition={{ duration: 1, delay: 0.7 }}
              />
            </div>
          </div>
        </motion.div>
      )}
    </motion.div>
  );
};

export default FeedbackForm;
